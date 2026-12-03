use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake};
use std::thread;
use std::time::Duration;

use torva::{ErrorKind, Module, Value, VirtualMachine};

const PROGRAM: &str = r#"
(import add_one (params int) (returns int))
(import slow_double (params int) (returns int))
(import fails (params) (returns int))
(import wrong (params) (returns int))

(func main (params int) (returns int) (registers 3)
  (call_host r1 add_one r0 1)
  (call_host r2 slow_double r1 1)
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
  (call_host r0 fails r0 0)
  (label end)
  (ret r0)
  (label handler)
  (load_int r0 -1)
  (ret r0)
  (handler start end handler r0))

(func uncaught (params) (returns int) (registers 1)
  (call_host r0 fails r0 0)
  (ret r0))

(func bad_type (params) (returns int) (registers 1)
  (call_host r0 wrong r0 0)
  (ret r0))
"#;

fn vm() -> VirtualMachine {
    VirtualMachine::builder(Module::from_text(PROGRAM).unwrap())
        .function("add_one", |args| match args {
            [Value::Int(n)] => Ok(Value::Int(n + 1)),
            _ => unreachable!("the verifier checked the argument types"),
        })
        // Answers from another thread, as an async runtime would.
        .function_async("slow_double", |args, reply| {
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(10));
                match args[..] {
                    [Value::Int(n)] => reply.send(Ok(Value::Int(n * 2))),
                    _ => unreachable!(),
                }
            });
        })
        .function("fails", |_| Err("out of cheese".into()))
        .function("wrong", |_| Ok(Value::from("not an int")))
        .workers(4)
        .build()
        .unwrap()
}

#[test]
fn host_functions() {
    let vm = vm();
    assert_eq!(
        vm.run("main", vec![Value::Int(4)]).unwrap().wait(),
        Ok(Value::Int(10))
    );
    assert_eq!(
        vm.run("both", vec![Value::Int(4)]).unwrap().wait(),
        Ok(Value::Int(20))
    );
    assert_eq!(vm.run("caught", vec![]).unwrap().wait(), Ok(Value::Int(-1)));

    let error = vm.run("uncaught", vec![]).unwrap().wait().unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::HostError));
    assert_eq!(
        error.message,
        "uncaught instruction 0: fails raised out of cheese"
    );

    let error = vm.run("bad_type", vec![]).unwrap().wait().unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::TypeError));
    assert_eq!(
        error.message,
        "bad_type instruction 0: wrong returned str, not int"
    );
}

#[test]
fn many_calls_at_once() {
    let vm = vm();
    let calls: Vec<_> = (0..1000)
        .map(|n| vm.run("main", vec![Value::Int(n)]).unwrap())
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

    let vm = vm();
    let wakes = Arc::new(Count(AtomicUsize::new(0)));
    let waker = wakes.clone().into();
    let mut cx = Context::from_waker(&waker);
    let mut call = pin!(vm.run("main", vec![Value::Int(1)]).unwrap());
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
fn builder_checks_functions() {
    let program = || Module::from_text(PROGRAM).unwrap();
    let missing = VirtualMachine::builder(program()).build().err().unwrap();
    assert_eq!(
        missing,
        "the program imports add_one, but no function was given for it"
    );

    let extra = VirtualMachine::builder(Module::from_text("").unwrap())
        .function("nope", |_| Ok(Value::Nil))
        .build()
        .err()
        .unwrap();
    assert_eq!(extra, "the program does not import nope");
}

#[test]
fn arguments_are_checked() {
    let vm = vm();
    assert_eq!(
        vm.run("main", vec![Value::from("x")]).err().unwrap(),
        "argument 0 of main is str, not int"
    );
}

#[test]
fn pending_calls_end_when_the_vm_drops() {
    let program = Module::from_text(
        "(import never (params) (returns int))
         (func main (params) (returns int) (registers 1) (call_host r0 never r0 0) (ret r0))",
    )
    .unwrap();
    let vm = VirtualMachine::builder(program)
        .function_async("never", |_, reply| std::mem::forget(reply))
        .build()
        .unwrap();
    let call = vm.run("main", vec![]).unwrap();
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
    let vm = VirtualMachine::builder(program)
        .trace(move |line| seen.lock().unwrap().push(line.to_string()))
        .build()
        .unwrap();
    let result = vm
        .run("add", vec![Value::Int(2), Value::Int(3)])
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
    // argument.
    let program = torva::compile(
        "fn size(items: list[str], name: str) -> int { return len(items) }
         fn main() -> int { return size([\"a\", \"b\"], \"x\") }",
    )
    .unwrap();
    let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = lines.clone();
    let vm = VirtualMachine::builder(program)
        .trace(move |line| seen.lock().unwrap().push(line.to_string()))
        .build()
        .unwrap();
    assert_eq!(vm.run("main", vec![]).unwrap().wait(), Ok(Value::Int(2)));
    let lines = lines.lock().unwrap();
    assert!(
        lines.contains(&r#"[run 1] main 4: call r4 size r0 2 ; r0=["a", "b"] r1="x""#.to_string()),
        "{lines:#?}"
    );
}
