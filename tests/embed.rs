use std::collections::HashMap;
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake};
use std::thread;
use std::time::Duration;

use torva::{
    ErrorKind, HostModule, Level, Library, Module, Signature, Type, Value, VirtualMachine,
};

/// Torva's libraries, bound under `std`.
fn std() -> HostModule {
    let libraries = Library::ALL
        .into_iter()
        .fold(HostModule::new(), |std, l| std.bind(l.name(), l));
    HostModule::new().bind("std", libraries)
}

/// Compiles `source` with Torva's libraries enabled under `std`.
fn compile_std(source: &str) -> Result<Module, torva::CompileError> {
    torva::compile_with(source, &std(), &HashMap::new(), &[])
}

/// A host function's signature: its parameters' types and what it returns.
fn sig<const N: usize>(params: [Type; N], returns: Type) -> Signature {
    Signature::new(params.map(|t| ("x", t)), returns)
}

const PROGRAM: &str = r#"
(version 3)
(library std.task task)
(import host.add_one (params int) (returns int))
(import host.slow_double (params int) (returns int))
(import host.fails (params) (returns int))
(import host.wrong (params) (returns int))

(func main (params int) (returns int) (registers 3)
  (call_host r1 host.add_one r0 1)
  (call_host r2 host.slow_double r1 1)
  (ret r2))

(func both (params int) (returns int) (registers 4)
  (async r1 main r0 1)
  (async r2 main r0 1)
  (await r1 r1)
  (await r2 r2)
  (add_int r3 r1 r2)
  (ret r3))

(func caught (params) (returns int) (registers 1)
  (label start)
  (call_host r0 host.fails r0 0)
  (label end)
  (ret r0)
  (label handler)
  (load_int r0 -1)
  (ret r0)
  (handler start end handler r0))

(func uncaught (params) (returns int) (registers 1)
  (call_host r0 host.fails r0 0)
  (ret r0))

(func bad_type (params) (returns int) (registers 1)
  (call_host r0 host.wrong r0 0)
  (ret r0))
"#;

fn vm() -> (VirtualMachine, Module) {
    let host = HostModule::new()
        .function(
            "add_one",
            sig([Type::Int], Type::Int),
            |_, args| match args {
                [Value::Int(n)] => Ok(Value::Int(n + 1)),
                _ => unreachable!("the verifier checked the argument types"),
            },
        )
        // Answers from another thread, as an async runtime would.
        .function_async("slow_double", sig([Type::Int], Type::Int), |args, reply| {
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(10));
                match args[..] {
                    [Value::Int(n)] => reply.send(Ok(Value::Int(n * 2))),
                    _ => unreachable!(),
                }
            });
        })
        .function("fails", sig([], Type::Int), |_, _| {
            Err("out of cheese".into())
        })
        .function("wrong", sig([], Type::Int), |_, _| {
            Ok(Value::from("not an int"))
        });
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind("host", host)
        .workers(4)
        .build()
        .unwrap();
    (vm, Module::from_text(PROGRAM).unwrap())
}

#[test]
fn host_functions() {
    let (vm, p) = vm();
    assert_eq!(
        vm.run(&p, "main", vec![Value::Int(4)]).unwrap().wait(),
        Ok(Value::Int(10))
    );
    assert_eq!(
        vm.run(&p, "both", vec![Value::Int(4)]).unwrap().wait(),
        Ok(Value::Int(20))
    );
    assert_eq!(
        vm.run(&p, "caught", vec![]).unwrap().wait(),
        Ok(Value::Int(-1))
    );

    let error = vm.run(&p, "uncaught", vec![]).unwrap().wait().unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::HostError));
    assert_eq!(
        error.message,
        "uncaught instruction 0: host.fails raised out of cheese"
    );

    let error = vm.run(&p, "bad_type", vec![]).unwrap().wait().unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::TypeError));
    assert_eq!(
        error.message,
        "bad_type instruction 0: host.wrong returned str, not int"
    );
}

#[test]
fn many_calls_at_once() {
    let (vm, p) = vm();
    let calls: Vec<_> = (0..1000)
        .map(|n| vm.run(&p, "main", vec![Value::Int(n)]).unwrap())
        .collect();
    for (n, call) in calls.into_iter().enumerate() {
        assert_eq!(call.wait(), Ok(Value::Int((n as i64 + 1) * 2)));
    }
}

#[test]
fn call_is_a_future() {
    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let (vm, p) = vm();
    let wakes = Arc::new(Count(AtomicUsize::new(0)));
    let waker = wakes.clone().into();
    let mut cx = Context::from_waker(&waker);
    let mut call = pin!(vm.run(&p, "main", vec![Value::Int(1)]).unwrap());
    loop {
        match call.as_mut().poll(&mut cx) {
            Poll::Ready(result) => {
                assert_eq!(result, Ok(Value::Int(4)));
                break;
            }
            Poll::Pending => thread::sleep(Duration::from_millis(1)),
        }
    }
    assert!(wakes.0.load(Ordering::SeqCst) >= 1);
}

#[test]
fn loading_checks_functions() {
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .build()
        .unwrap();
    let program = Module::from_text(PROGRAM).unwrap();
    let missing = vm.run(&program, "main", vec![Value::Int(1)]).err().unwrap();
    assert_eq!(
        missing,
        "the program imports host.add_one, but no function was given for it"
    );
    // A VM may have functions a program doesn't import.
    let vm = vm_with_extra();
    let empty = torva::compile("fn main() { }").unwrap();
    assert!(vm.run(&empty, "main", vec![]).is_ok());
}

fn vm_with_extra() -> VirtualMachine {
    VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new().function("nope", sig([], Type::Nil), |_, _| Ok(Value::Nil)),
        )
        .build()
        .unwrap()
}

#[test]
fn one_vm_runs_many_programs() {
    let (vm, first) = vm();
    let second = torva::compile("fn main(n: int) -> int { return n * 100 }").unwrap();
    let calls: Vec<_> = (0..100)
        .map(|n| {
            let program = if n % 2 == 0 { &first } else { &second };
            (n, vm.run(program, "main", vec![Value::Int(n)]).unwrap())
        })
        .collect();
    for (n, call) in calls {
        let expected = if n % 2 == 0 { (n + 1) * 2 } else { n * 100 };
        assert_eq!(call.wait(), Ok(Value::Int(expected)));
    }
    // A function loads its module once, and can be called many times.
    let times_100 = vm.function(&second, "main").unwrap();
    assert_eq!(times_100.name(), "main");
    let calls: Vec<_> = (0..10)
        .map(|n| times_100.call(vec![Value::Int(n)]).unwrap())
        .collect();
    for (n, call) in calls.into_iter().enumerate() {
        assert_eq!(call.wait(), Ok(Value::Int(n as i64 * 100)));
    }
    assert_eq!(
        vm.function(&second, "nope").err().unwrap(),
        "no function nope"
    );
}

#[test]
fn arguments_are_checked() {
    let (vm, p) = vm();
    assert_eq!(
        vm.run(&p, "main", vec![Value::from("x")]).err().unwrap(),
        "argument 0 of main is str, not int"
    );
}

#[test]
fn pending_calls_end_when_the_vm_drops() {
    let program = Module::from_text(
        "(version 3) (import host.never (params) (returns int))
         (func main (params) (returns int) (registers 1) (call_host r0 host.never r0 0) (ret r0))",
    )
    .unwrap();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new().function_async("never", sig([], Type::Int), |_, reply| {
                std::mem::forget(reply)
            }),
        )
        .build()
        .unwrap();
    let p = program;
    let call = vm.run(&p, "main", vec![]).unwrap();
    drop(vm);
    let error = call.wait().unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::Cancelled));
}

#[test]
fn formats_round_trip() {
    let program = Module::from_text(PROGRAM).unwrap();
    let binary = program.to_bytes();
    let again = Module::from_bytes(&binary).unwrap();
    assert_eq!(again.to_bytes(), binary);
    assert_eq!(
        Module::from_text(&again.to_text()).unwrap().to_bytes(),
        binary
    );
}

#[test]
fn traces_each_instruction() {
    let program = torva::compile("fn add(a: int, b: int) -> int { return a + b }").unwrap();
    let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = lines.clone();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .trace(move |line| seen.lock().unwrap().push(line.to_string()))
        .build()
        .unwrap();
    let p = program;
    let result = vm
        .run(&p, "add", vec![Value::Int(2), Value::Int(3)])
        .unwrap()
        .wait();
    assert_eq!(result, Ok(Value::Int(5)));
    assert_eq!(
        *lines.lock().unwrap(),
        [
            "[run 1] add 0: add_int r2 r0 r1 ; r0=2 r1=3",
            "[run 1] add 1: ret r2 ; r2=5"
        ]
    );
    // Objects show their contents, strings are quoted, and calls show every
    // argument. The branch keeps `size` a call rather than inlined.
    let program = torva::compile(
        "fn size(items: list[str], name: str) -> int {
             if name == \"\" { return 0 }
             return len(items)
         }
         fn main() -> int { return size([\"a\", \"b\"], \"x\") }",
    )
    .unwrap();
    let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = lines.clone();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .trace(move |line| seen.lock().unwrap().push(line.to_string()))
        .build()
        .unwrap();
    let p = program;
    assert_eq!(
        vm.run(&p, "main", vec![]).unwrap().wait(),
        Ok(Value::Int(2))
    );
    let lines = lines.lock().unwrap();
    assert!(
        lines.contains(&r#"[run 1] main 4: call r4 size r0 2 ; r0=["a", "b"] r1="x""#.to_string()),
        "{lines:#?}"
    );
}

#[test]
fn stored_defaults_fill_in_left_out_arguments() {
    let source = "fn greet(name: str, greeting: str = \"hi\", ratio: float = 2, xs: list[int] = []) -> str {\n\
                  return greeting + \" \" + name + \" \" + str(ratio) + \" \" + str(len(xs))\n}";
    let compiled = torva::compile(source).unwrap();
    let text = compiled.to_text();
    assert!(text.contains("(defaults \"hi\" 2.0 list)"), "{text}");
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .build()
        .unwrap();
    for module in [
        compiled.clone(),
        Module::from_text(&text).unwrap(),
        Module::from_bytes(&compiled.to_bytes()).unwrap(),
    ] {
        assert_eq!(module.to_bytes(), compiled.to_bytes());
        let ann = vm
            .run(&module, "greet", vec![Value::from("ann")])
            .unwrap()
            .wait();
        assert_eq!(ann.unwrap(), Value::from("hi ann 2.0 0"));
        let args = vec![Value::from("bob"), Value::from("yo"), Value::Int(3)];
        let bob = vm.run(&module, "greet", args).unwrap().wait();
        assert_eq!(bob.unwrap(), Value::from("yo bob 3.0 0"));
    }
    let error = vm.run(&compiled, "greet", vec![]).err().unwrap();
    assert_eq!(error, "greet takes 1 to 4 arguments, got 0");
    for (bad, message) in [
        (
            "(version 3) (func f (params int) (defaults \"x\") (returns int) (registers 1) (ret r0))",
            "parameter 0 of type int cannot default to \"x\"",
        ),
        (
            "(version 3) (func f (params int) (defaults 1 2) (returns int) (registers 1) (ret r0))",
            "more defaults than parameters",
        ),
        (
            "(version 3) (func f (params list[int]) (defaults map) (returns nil) (registers 1) (ret r0))",
            "parameter 0 of type list[int] cannot default to map",
        ),
    ] {
        let error = Module::from_text(bad).err().unwrap();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn programs_log_to_the_vm_logger() {
    let program = compile_std(
        "from std import log\nfn f(name: str) {\n log.info(\"hi \" + name)\n log.error(\"oops\")\n}",
    )
    .unwrap();
    let logged = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = logged.clone();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("log", Library::Log))
        .logger(move |level, message| seen.lock().unwrap().push((level, message.to_string())))
        .build()
        .unwrap();
    vm.run(&program, "f", vec![Value::from("ann")])
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(
        *logged.lock().unwrap(),
        [
            (Level::Info, "hi ann".to_string()),
            (Level::Error, "oops".to_string())
        ]
    );
    // Without a logger, logging does nothing.
    let quiet = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("log", Library::Log))
        .build()
        .unwrap();
    quiet
        .run(&program, "f", vec![Value::from("ann")])
        .unwrap()
        .wait()
        .unwrap();
}

const TASKS: &str = r#"
(version 3)
(library std.task task)
(import host.pass (params any) (returns task[int]))
(import host.slow (params) (returns int))
(import host.done (params int) (returns nil))

(func text (params) (returns str) (registers 1)
  (load_string r0 "x")
  (ret r0))

(func from_host (params) (returns int) (registers 2)
  (async r0 text r0 0)
  (call_host r1 host.pass r0 1)
  (await r1 r1)
  (ret r1))

(func spawn (params) (returns task[str]) (registers 1)
  (async r0 text r0 0)
  (ret r0))

(func take (params task[int]) (returns int) (registers 1)
  (await r0 r0)
  (ret r0))

(func inner (params) (returns int) (registers 1)
  (call_host r0 host.slow r0 0)
  (ret r0))

(func outer (params) (returns nil) (registers 2)
  (async r0 inner r0 0)
  (await r0 r0)
  (call_host r1 host.done r0 1)
  (ret r1))

(func detach (params) (returns nil) (registers 1)
  (async r0 outer r0 0)
  (load_nil r0)
  (ret r0))
"#;

fn task_vm(done: std::sync::mpsc::Sender<Value>) -> (VirtualMachine, Module) {
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new()
                .function(
                    "pass",
                    sig([Type::Any], Type::Task(Box::new(Type::Int))),
                    |_, args| Ok(args[0].clone()),
                )
                .function_async("slow", sig([], Type::Int), |_, reply| {
                    thread::spawn(move || {
                        thread::sleep(Duration::from_millis(50));
                        reply.send(Ok(Value::Int(7)));
                    });
                })
                .function("done", sig([Type::Int], Type::Nil), move |_, args| {
                    done.send(args[0].clone()).unwrap();
                    Ok(Value::Nil)
                }),
        )
        .build()
        .unwrap();
    (vm, Module::from_text(TASKS).unwrap())
}

#[test]
fn tasks_cannot_be_passed_in() {
    let (vm, p) = task_vm(std::sync::mpsc::channel().0);
    let error = vm.run(&p, "from_host", vec![]).unwrap().wait().unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::TypeError));
    assert_eq!(
        error.message,
        "from_host instruction 1: host.pass returned a task, which cannot be passed in"
    );
    let Ok(task @ Value::Task(_)) = vm.run(&p, "spawn", vec![]).unwrap().wait() else {
        panic!("spawn returns its task");
    };
    assert_eq!(
        vm.run(&p, "take", vec![task]).err().unwrap(),
        "argument 0 of take is a task, which cannot be passed in"
    );
}

#[test]
fn tasks_outlive_the_run_that_started_them() {
    let (sender, done) = std::sync::mpsc::channel();
    let (vm, p) = task_vm(sender);
    assert_eq!(vm.run(&p, "detach", vec![]).unwrap().wait(), Ok(Value::Nil));
    assert_eq!(done.recv_timeout(Duration::from_secs(5)), Ok(Value::Int(7)));
}

#[test]
fn an_interrupted_host_call_is_dropped() {
    let program = Module::from_text(
        r#"
(version 3)
(import host.slow (params) (returns str))
(import host.quick (params) (returns int))
(func main (params) (returns int) (registers 3)
  (label start)
  (call_host r0 host.slow r0 0)
  (label end)
  (load_int r1 0)
  (ret r1)
  (label handler)
  (call_host r1 host.quick r0 0)
  (add_int r1 r1 r1)
  (ret r1)
  (handler start end handler r2))
"#,
    )
    .unwrap();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new()
                .function_async("slow", sig([], Type::Str), |_, reply| {
                    thread::spawn(move || {
                        thread::sleep(Duration::from_millis(200));
                        reply.send(Ok(Value::from("late")));
                    });
                })
                .function("quick", sig([], Type::Int), |_, _| Ok(Value::Int(1))),
        )
        .build()
        .unwrap();
    let call = vm.run(&program, "main", vec![]).unwrap();
    thread::sleep(Duration::from_millis(50));
    vm.interrupt();
    assert_eq!(call.wait(), Ok(Value::Int(2)));
}

#[test]
fn loading_is_bounded() {
    // Many registers and few joins: kept small.
    let mut text = String::from("(version 3) (func f (params) (returns int) (registers 65535)\n");
    text.push_str(&"  (load_int r0 1)\n".repeat(2000));
    text.push_str("  (ret r0))\n");
    let bytes = Module::from_text(&text).unwrap().to_bytes();
    assert!(Module::from_bytes(&bytes).is_ok());
    // A join at every instruction: refused.
    let mut text = String::from("(version 3) (func f (params) (returns int) (registers 65535)\n");
    for i in 0..2000 {
        text.push_str(&format!("  (jump L{i})\n  (label L{i})\n"));
    }
    text.push_str("  (load_int r0 1)\n  (ret r0))\n");
    let error = Module::from_text(&text).err().unwrap();
    assert!(error.contains("too large to verify"), "{error}");
    // Deep nesting: refused, not a stack overflow.
    let n = 1_000_000;
    let error = Module::from_text(&format!("{}{}", "(".repeat(n), ")".repeat(n)))
        .err()
        .unwrap();
    assert_eq!(error, "line 1: nested too deeply");
}

#[test]
fn host_function_names_are_checked() {
    let build = |namespace: &str, name: &str| {
        VirtualMachine::builder()
            .bind(
                namespace,
                HostModule::new().function(name, sig([], Type::Nil), |_, _| Ok(Value::Nil)),
            )
            .build()
            .err()
    };
    assert_eq!(build("db", "query"), None);
    assert_eq!(
        build("db.", "query").unwrap(),
        "\"db.\" in bind is not a name; nest modules for deeper namespaces"
    );
    assert_eq!(
        build("db", "a.b").unwrap(),
        "\"a.b\" in db is not a name; nest modules for deeper namespaces"
    );
    let nested = VirtualMachine::builder()
        .bind(
            "acme",
            HostModule::new().bind(
                "db",
                HostModule::new().function("query", sig([], Type::Nil), |_, _| Ok(Value::Nil)),
            ),
        )
        .build();
    assert!(nested.is_ok());
    let twice = VirtualMachine::builder()
        .bind("db", HostModule::new())
        .bind("db", HostModule::new())
        .build()
        .err();
    assert_eq!(twice.unwrap(), "db is bound twice");
    let nil = || HostModule::new().function("log", sig([], Type::Nil), |_, _| Ok(Value::Nil));
    let merged = VirtualMachine::builder()
        .bind_all(HostModule::new().bind("host", nil()))
        .bind_all(HostModule::new().bind("host", nil()))
        .build()
        .err();
    assert_eq!(merged.unwrap(), "host is bound twice");
    let repeated = VirtualMachine::builder()
        .bind(
            "host",
            nil().function("log", sig([], Type::Nil), |_, _| Ok(Value::Nil)),
        )
        .build()
        .err();
    assert_eq!(repeated.unwrap(), "host.log is bound twice");
    let bare = VirtualMachine::builder().bind_all(nil()).build().err();
    assert_eq!(
        bare.unwrap(),
        "function log is in no namespace; bind a module with it"
    );
}

/// Who a run is for, in `run_with`'s context.
struct User(&'static str);

#[test]
fn host_functions_get_the_run_context() {
    let bind = std().bind(
        "host",
        HostModule::new().function("who", sig([], Type::Str), |call, _| {
            Ok(Value::from(
                call.context::<User>().map_or("nobody", |u| u.0),
            ))
        }),
    );
    let program = torva::compile_with(
        "from host import who
         from std import task
         fn direct() -> str { return who() }
         fn in_task() -> str { return task.start(direct).wait() }",
        &bind,
        &HashMap::new(),
        &[],
    )
    .unwrap();
    let vm = VirtualMachine::builder().bind_all(bind).build().unwrap();
    let run = |name: &str, user: Option<&'static str>| {
        match user {
            Some(user) => vm.run_with(&program, name, vec![], User(user)),
            None => vm.run(&program, name, vec![]),
        }
        .unwrap()
        .wait()
        .unwrap()
    };
    assert_eq!(run("direct", Some("ann")), Value::from("ann"));
    assert_eq!(run("in_task", Some("bo")), Value::from("bo"));
    assert_eq!(run("direct", None), Value::from("nobody"));
    let direct = vm.function(&program, "direct").unwrap();
    let called = direct.call_with(vec![], User("cy")).unwrap().wait();
    assert_eq!(called, Ok(Value::from("cy")));
    // A context of another type isn't the one asked for.
    let other = vm
        .run_with(&program, "direct", vec![], 5_i64)
        .unwrap()
        .wait();
    assert_eq!(other, Ok(Value::from("nobody")));
}

#[test]
fn libraries_are_enabled_where_modules_use_them() {
    let program = compile_std(
        "from std import task\nfn one() -> int { return 1 }\nfn f() -> int { return task.start(one).wait() }",
    )
    .unwrap();
    assert_eq!(
        program.libraries(),
        [("std.task".to_string(), Library::Task)]
    );
    let run = |vm: VirtualMachine| vm.run(&program, "f", vec![]).map(|call| call.wait());
    let at = |namespace: &str, library| {
        VirtualMachine::builder()
            .bind(namespace, HostModule::new().bind("task", library))
            .build()
            .unwrap()
    };
    assert_eq!(run(at("std", Library::Task)), Ok(Ok(Value::Int(1))));
    let refused =
        Err("the program uses library task at std.task, but it isn't enabled there".into());
    assert_eq!(run(VirtualMachine::builder().build().unwrap()), refused);
    assert_eq!(run(at("rt", Library::Task)), refused);
    assert_eq!(run(at("std", Library::Log)), refused);
    // A module can't use an instruction of a library it doesn't declare.
    let undeclared = "(version 3)\n(func f (params) (returns nil) (registers 1)\n  (async r0 f r0 0)\n  (ret r0))";
    assert_eq!(
        Module::from_text(undeclared).err().unwrap(),
        "f: instruction 0 (async): needs library task, which isn't declared"
    );
    let conflict = VirtualMachine::builder()
        .bind(
            "db",
            HostModule::new()
                .function("query", sig([], Type::Nil), |_, _| Ok(Value::Nil))
                .bind("query", Library::Math),
        )
        .build()
        .err();
    assert_eq!(conflict.unwrap(), "db.query is bound twice");
}

#[test]
fn libraries_import_whole_or_by_member() {
    let libraries = || {
        HostModule::new()
            .bind("task", Library::Task)
            .bind("std", HostModule::new().bind("math", Library::Math))
            .bind("log", Library::Log)
    };
    let source = "import task
import std.math as m
from std.math import floor, pi
from log import info as say
fn one(x: float) -> int { return floor(x * pi) }
fn f(x: float) -> int {
    say(\"f\")
    return task.start(one, x).wait() + m.floor(m.pi)
}";
    let program = torva::compile_with(source, &libraries(), &HashMap::new(), &[]).unwrap();
    assert_eq!(
        program.libraries(),
        [
            ("log".to_string(), Library::Log),
            ("std.math".to_string(), Library::Math),
            ("task".to_string(), Library::Task)
        ]
    );
    let vm = VirtualMachine::builder()
        .bind_all(libraries())
        .build()
        .unwrap();
    let result = vm
        .run(&program, "f", vec![Value::Float(1.0)])
        .unwrap()
        .wait();
    assert_eq!(result, Ok(Value::Int(6)));
    let error = |source: &str| {
        torva::compile_with(source, &libraries(), &HashMap::new(), &[])
            .err()
            .unwrap()
            .message
    };
    assert_eq!(error("import nope"), "line 1: no library is bound to nope");
    assert_eq!(error("from task import stop"), "line 1: task has no stop");
}
