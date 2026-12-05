use std::time::{Duration, Instant};

use torva::{ErrorKind, Exception, Limits, Module, Value, VirtualMachine};

const PROGRAM: &str = r#"
(func spin (params) (returns nil) (registers 1)
  (label top)
  (jump top))

; Tries to catch everything, which must not stop LimitExceeded.
(func guarded_spin (params) (returns int) (registers 1)
  (label start)
  (call r0 spin r0 0)
  (label end)
  (load_int r0 0)
  (ret r0)
  (label caught)
  (load_int r0 1)
  (ret r0)
  (handler start end caught r0))

(func burn (params int) (returns int) (registers 3)
  (load_int r1 0)
  (label top)
  (lt_int r2 r1 r0)
  (jump_unless r2 done)
  (add_int_const r1 r1 1)
  (jump top)
  (label done)
  (ret r1))

(func four (params int) (returns int) (registers 6)
  (async r1 burn r0 1)
  (async r2 burn r0 1)
  (async r3 burn r0 1)
  (async r4 burn r0 1)
  (await r1 r1)
  (await r2 r2)
  (await r3 r3)
  (await r4 r4)
  (add_int r5 r1 r2)
  (add_int r5 r5 r3)
  (add_int r5 r5 r4)
  (ret r5))

(func wait_on_spin (params) (returns nil) (registers 1)
  (async r0 spin r0 0)
  (await r0 r0)
  (ret r0))

(func grow (params) (returns str) (registers 1)
  (load_string r0 "x")
  (label top)
  (add r0 r0 r0)
  (jump top))

(func deep (params int) (returns int) (registers 200)
  (add_int_const r0 r0 1)
  (call r0 deep r0 1)
  (ret r0))

; Starts n short tasks without waiting on them.
(func many (params int) (returns int) (registers 5)
  (load_int r1 0)
  (load_int r3 10)
  (label top)
  (lt_int r2 r1 r0)
  (jump_unless r2 done)
  (async r4 burn r3 1)
  (add_int_const r1 r1 1)
  (jump top)
  (label done)
  (ret r1))

; Each call waits on two tasks it starts, so tasks block for slots that only
; their own waiting tasks hold.
(func tree (params int) (returns int) (registers 5)
  (lt_int_const r1 r0 2)
  (jump_unless r1 split)
  (ret r0)
  (label split)
  (sub_int_const r3 r0 1)
  (async r1 tree r3 1)
  (sub_int_const r3 r0 2)
  (async r2 tree r3 1)
  (await r1 r1)
  (await r2 r2)
  (add_int r4 r1 r2)
  (ret r4))
"#;

/// A VM and the module to run on it.
type Loaded = (VirtualMachine, Module);

fn loaded(vm: VirtualMachine, module: Module) -> Loaded {
    (vm, module)
}

fn vm(limits: Limits) -> Loaded {
    let vm = VirtualMachine::builder()
        .limits(limits)
        .workers(4)
        .build()
        .unwrap();
    loaded(vm, Module::from_text(PROGRAM).unwrap())
}

fn run((vm, program): &Loaded, name: &str, args: Vec<Value>) -> Result<Value, Exception> {
    vm.run(program, name, args).unwrap().wait()
}

fn exceeded(result: Result<Value, Exception>, limit: &str) {
    let error = result.unwrap_err();
    assert_eq!(
        error.value,
        Value::Error(ErrorKind::LimitExceeded),
        "{error}"
    );
    assert!(
        error.message.contains(&format!("{limit} limit exceeded (")),
        "{error}"
    );
}

#[test]
fn fuel() {
    let vm = vm(Limits {
        fuel: Some(1_000),
        ..Limits::default()
    });
    assert_eq!(run(&vm, "burn", vec![Value::Int(100)]), Ok(Value::Int(100)));
    exceeded(run(&vm, "burn", vec![Value::Int(10_000)]), "fuel");
    let error = run(&vm, "spin", vec![]).unwrap_err();
    assert!(
        error
            .message
            .ends_with("fuel limit exceeded (1,000 of 1,000)"),
        "{error}"
    );
    exceeded(run(&vm, "guarded_spin", vec![]), "fuel");
    // Tasks draw on the same fuel as the call that started them.
    // Fibers running at once reserve their fuel, so they spend exactly it.
    for _ in 0..20 {
        let error = run(&vm, "four", vec![Value::Int(400)]).unwrap_err();
        assert!(
            error
                .message
                .ends_with("fuel limit exceeded (1,000 of 1,000)"),
            "{error}"
        );
    }
    // Each call has its own budget, so the VM keeps working.
    assert_eq!(run(&vm, "burn", vec![Value::Int(100)]), Ok(Value::Int(100)));
}

#[test]
fn time() {
    let vm = vm(Limits {
        time: Some(Duration::from_millis(50)),
        ..Limits::default()
    });
    let start = Instant::now();
    exceeded(run(&vm, "spin", vec![]), "time");
    // A fiber waiting on a task is woken to fail too.
    exceeded(run(&vm, "wait_on_spin", vec![]), "time");
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(run(&vm, "burn", vec![Value::Int(10)]), Ok(Value::Int(10)));
}

#[test]
fn memory() {
    let vm = vm(Limits {
        memory: Some(100_000),
        ..Limits::default()
    });
    exceeded(run(&vm, "grow", vec![]), "memory");
    exceeded(run(&vm, "deep", vec![Value::Int(0)]), "memory");
    assert_eq!(run(&vm, "burn", vec![Value::Int(10)]), Ok(Value::Int(10)));
}

#[test]
fn tasks() {
    let vm = vm(Limits {
        tasks: Some(10),
        time: Some(Duration::from_secs(10)),
        ..Limits::default()
    });
    // A full task limit makes `task.start` wait for a slot.
    assert_eq!(
        run(&vm, "many", vec![Value::Int(1_000)]),
        Ok(Value::Int(1_000))
    );
    assert_eq!(run(&vm, "four", vec![Value::Int(10)]), Ok(Value::Int(40)));
    // Unless every task is waiting on the run itself.
    let error = run(&vm, "tree", vec![Value::Int(20)]).unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::Deadlock), "{error}");
    assert!(
        error
            .message
            .ends_with("deadlock: every task is waiting for a task slot"),
        "{error}"
    );
}

#[test]
fn cores() {
    // CI runners' vCPUs share physical cores, so the speedup isn't there to measure.
    if std::env::var_os("CI").is_some() {
        return;
    }
    const N: i64 = 10_000_000;
    let elapsed = |cores| {
        let vm = vm(Limits {
            cores,
            ..Limits::default()
        });
        let start = Instant::now();
        assert_eq!(run(&vm, "four", vec![Value::Int(N)]), Ok(Value::Int(4 * N)));
        start.elapsed()
    };
    let one = elapsed(Some(1));
    let all = elapsed(None);
    assert!(one > all * 2, "one core: {one:?}, four: {all:?}");
}

#[test]
fn host_panics_and_silence() {
    let program = Module::from_text(
        "(import boom (params) (returns int))
         (import silent (params) (returns int))
         (func boom_once (params) (returns int) (registers 1) (call_host r0 boom r0 0) (ret r0))
         (func wait (params) (returns int) (registers 1) (call_host r0 silent r0 0) (ret r0))",
    )
    .unwrap();
    let vm = VirtualMachine::builder()
        .function("boom", |_| panic!("kaboom"))
        .function_async("silent", |_, reply| std::mem::forget(reply))
        .limits(Limits {
            host_time: Some(Duration::from_millis(50)),
            ..Limits::default()
        })
        .workers(1)
        .build()
        .unwrap();
    let vm = loaded(vm, program);
    for _ in 0..3 {
        // The single worker survives each panic.
        let error = run(&vm, "boom_once", vec![]).unwrap_err();
        assert_eq!(error.value, Value::Error(ErrorKind::HostError));
        assert_eq!(
            error.message,
            "boom_once instruction 0: boom ended without replying"
        );
    }
    let error = run(&vm, "wait", vec![]).unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::HostError));
    assert_eq!(
        error.message,
        "wait instruction 0: silent did not reply within 50ms"
    );
}

#[test]
fn host_times_per_function() {
    let program = Module::from_text(
        "(import slow (params) (returns int))
         (import quick (params) (returns int))
         (func call_slow (params) (returns int) (registers 1) (call_host r0 slow r0 0) (ret r0))
         (func call_quick (params) (returns int) (registers 1) (call_host r0 quick r0 0) (ret r0))",
    )
    .unwrap();
    let vm = VirtualMachine::builder()
        .function_async("slow", |_, reply| std::mem::forget(reply))
        .function_async("quick", |_, reply| std::mem::forget(reply))
        .limits(Limits {
            host_time: Some(Duration::from_millis(300)),
            host_times: [("quick".to_string(), Duration::from_millis(20))].into(),
            ..Limits::default()
        })
        .build()
        .unwrap();
    let vm = loaded(vm, program);
    let message = |name| run(&vm, name, vec![]).unwrap_err().message;
    assert_eq!(
        message("call_quick"),
        "call_quick instruction 0: quick did not reply within 20ms"
    );
    assert_eq!(
        message("call_slow"),
        "call_slow instruction 0: slow did not reply within 300ms"
    );

    let unknown = VirtualMachine::builder()
        .limits(Limits {
            host_times: [("nope".to_string(), Duration::from_secs(1))].into(),
            ..Limits::default()
        })
        .build()
        .err()
        .unwrap();
    assert_eq!(
        unknown,
        "host_times names nope, which is not a function given"
    );
}

/// Found by fuzzing: catching the stack overflow and retrying never jumped,
/// so it spent no fuel and never noticed its time limit.
#[test]
fn handler_loops_are_limited() {
    let program = || {
        Module::from_text(
            "(func retry (params) (returns int) (registers 1)
               (label start)
               (call r0 retry r0 0)
               (label end)
               (ret r0)
               (handler start end start r0))",
        )
        .unwrap()
    };
    for (limits, limit) in [
        (
            Limits {
                fuel: Some(100_000),
                ..Limits::default()
            },
            "fuel",
        ),
        (
            Limits {
                time: Some(Duration::from_millis(50)),
                ..Limits::default()
            },
            "time",
        ),
    ] {
        let vm = VirtualMachine::builder().limits(limits).build().unwrap();
        let vm = loaded(vm, program());
        exceeded(run(&vm, "retry", vec![]), limit);
    }
}

const HEAP: &str = r#"
(import big (params) (returns list[int]))

; Leaves garbage near the memory limit, so storing the host's list collects.
(func collect_on_import (params) (returns int) (registers 4)
  (load_int r0 0)
  (label top)
  (new_list r1 int r0 1)
  (add_int_const r0 r0 1)
  (lt_int_const r2 r0 4000)
  (jump_if r2 top)
  (call_host r1 big r0 0)
  (length r3 r1)
  (ret r3))

; A list of the previous list twice, `levels` times: tiny in the heap, but
; 2^levels lists when copied out.
(func doubled (params int) (returns any) (registers 4)
  (load_int r1 0)
  (new_list r1 any r1 1)
  (label top)
  (move r2 r1)
  (new_list r1 any r1 2)
  (sub_int_const r0 r0 1)
  (gt_int_const r3 r0 0)
  (jump_if r3 top)
  (ret r1))
"#;

fn heap_vm() -> Loaded {
    let vm = VirtualMachine::builder()
        .function("big", |_| {
            Ok(Value::List(std::sync::Arc::new(
                (0..1000).map(Value::Int).collect(),
            )))
        })
        .limits(Limits {
            memory: Some(200_000),
            ..Limits::default()
        })
        .build()
        .unwrap();
    loaded(vm, Module::from_text(HEAP).unwrap())
}

#[test]
fn values_coming_in_survive_a_collection() {
    let vm = heap_vm();
    assert_eq!(run(&vm, "collect_on_import", vec![]), Ok(Value::Int(1000)));
}

#[test]
fn copies_out_count_against_memory() {
    let vm = heap_vm();
    assert!(run(&vm, "doubled", vec![Value::Int(3)]).is_ok());
    let start = Instant::now();
    exceeded(run(&vm, "doubled", vec![Value::Int(40)]), "memory");
    assert!(start.elapsed() < Duration::from_secs(1));
}
