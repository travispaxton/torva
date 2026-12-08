use std::collections::HashMap;
use std::time::{Duration, Instant};

use torva::{
    ErrorKind, Exception, FuelMode, HostModule, Library, Limits, Module, Signature, Type, Value,
    VirtualMachine,
};

/// Torva's libraries, bound under `std`.
fn std() -> HostModule {
    let libraries = Library::ALL
        .into_iter()
        .fold(HostModule::new(), |std, l| std.bind(l.name(), l));
    HostModule::new().bind("std", libraries)
}

/// Compiles `source` with Torva's libraries under `std`, and host function
/// `host.NAME` with `signature`, as the VM that runs it binds it.
fn compile_host(
    source: &str,
    name: &str,
    signature: Signature,
) -> Result<Module, torva::CompileError> {
    let host = HostModule::new().function(name, signature, |_, _| unreachable!());
    torva::compile_with(source, &std().bind("host", host), &HashMap::new(), &[])
}

/// A host function's signature: its parameters' types and what it returns.
fn sig<const N: usize>(params: [Type; N], returns: Type) -> Signature {
    Signature::new(params.map(|t| ("x", t)), returns)
}

const PROGRAM: &str = r#"
(version 3)
(library std.task task)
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
        .bind("std", HostModule::new().bind("task", Library::Task))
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
    // Fibers running at once share the same fuel counter.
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
fn parallel_fibers_can_spend_the_exact_fuel_limit() {
    // 12 instructions in the caller plus four tasks of 4 * 100 + 4 each.
    let vm = vm(Limits {
        fuel: Some(1_628),
        ..Limits::default()
    });
    for _ in 0..20 {
        assert_eq!(run(&vm, "four", vec![Value::Int(100)]), Ok(Value::Int(400)));
    }
}

#[test]
fn fuel_counts_events_in_the_selected_mode() {
    let program = Module::from_text(
        "(version 3)
         (func straight (params) (returns int) (registers 1)
           (load_int r0 1)
           (add_int_const r0 r0 1)
           (ret r0))
         (func count (params int) (returns int) (registers 3)
           (load_int r1 0)
           (label top)
           (add_int_const r1 r1 1)
           (lt_int r2 r1 r0)
           (jump_if r2 top)
           (ret r1))
         (func calls (params) (returns int) (registers 1)
           (call r0 straight r0 0)
           (call r0 straight r0 0)
           (ret r0))
         (func catches (params int) (returns int) (registers 2)
           (label start)
           (div_int r1 r0 r0)
           (label end)
           (ret r1)
           (label caught)
           (load_int r1 7)
           (ret r1)
           (handler start end caught r1))",
    )
    .unwrap();
    let run = |mode, fuel, name, args| {
        let vm = VirtualMachine::builder()
            .bind("std", HostModule::new().bind("task", Library::Task))
            .workers(1)
            .limits(Limits {
                fuel: Some(fuel),
                ..Limits::default()
            })
            .fuel_mode(mode)
            .build()
            .unwrap();
        vm.run(&program, name, args).unwrap().wait()
    };
    use FuelMode::{ControlFlow, Instructions};
    for (mode, fuel, name, args, result) in [
        (Instructions, 3, "straight", vec![], 2),
        (Instructions, 302, "count", vec![Value::Int(100)], 100),
        (Instructions, 9, "calls", vec![], 2),
        (ControlFlow, 99, "count", vec![Value::Int(100)], 100),
        (ControlFlow, 2, "calls", vec![], 2),
        (ControlFlow, 1, "catches", vec![Value::Int(0)], 7),
    ] {
        assert_eq!(run(mode, fuel, name, args.clone()), Ok(Value::Int(result)));
        exceeded(run(mode, fuel - 1, name, args), "fuel");
    }
    assert_eq!(run(ControlFlow, 0, "straight", vec![]), Ok(Value::Int(2)));
}

#[test]
fn fuel_counts_events_once_across_waits() {
    let program = Module::from_text(
        "(version 3)
         (library std.task task)
         (import host.work (params) (returns int))
         (func host_wait (params) (returns int) (registers 1)
           (call_host r0 host.work r0 0)
           (ret r0))
         (func task_wait (params) (returns int) (registers 1)
           (async r0 host_wait r0 0)
           (await r0 r0)
           (ret r0))
         (func slot_wait (params) (returns int) (registers 2)
           (async r0 host_wait r0 0)
           (async r1 host_wait r1 0)
           (await r0 r0)
           (await r1 r1)
           (ret r1))",
    )
    .unwrap();
    let run = |mode, fuel, name| {
        let vm = VirtualMachine::builder()
            .bind("std", HostModule::new().bind("task", Library::Task))
            .bind(
                "host",
                HostModule::new().function("work", sig([], Type::Int), |_, _| Ok(Value::Int(7))),
            )
            .workers(1)
            .fuel_mode(mode)
            .limits(Limits {
                fuel: Some(fuel),
                tasks: Some(1),
                ..Limits::default()
            })
            .trace(|_| {})
            .build()
            .unwrap();
        vm.run(&program, name, vec![]).unwrap().wait()
    };
    use FuelMode::{ControlFlow, Instructions};
    for (mode, fuel, name) in [
        (Instructions, 2, "host_wait"),
        (Instructions, 5, "task_wait"),
        (Instructions, 9, "slot_wait"),
        (ControlFlow, 1, "host_wait"),
        (ControlFlow, 2, "task_wait"),
        (ControlFlow, 4, "slot_wait"),
    ] {
        assert_eq!(run(mode, fuel, name), Ok(Value::Int(7)));
        exceeded(run(mode, fuel - 1, name), "fuel");
    }
}

/// In control-flow mode, catching an interrupt costs a unit like catching
/// any other error.
#[test]
fn control_flow_fuel_counts_a_caught_interrupt() {
    let program = Module::from_text(
        "(version 3)
         (import host.wait (params) (returns int))
         (func main (params) (returns int) (registers 2)
           (label start)
           (call_host r0 host.wait r0 0)
           (label end)
           (ret r0)
           (label handler)
           (load_int r0 1)
           (ret r0)
           (handler start end handler r1))",
    )
    .unwrap();
    let run = |fuel| {
        let (waiting, replies) = std::sync::mpsc::channel();
        let vm = VirtualMachine::builder()
            .bind("std", HostModule::new().bind("task", Library::Task))
            .bind(
                "host",
                HostModule::new().function_async("wait", sig([], Type::Int), move |_, reply| {
                    waiting.send(reply).unwrap()
                }),
            )
            .workers(1)
            .fuel_mode(FuelMode::ControlFlow)
            .limits(Limits {
                fuel: Some(fuel),
                ..Limits::default()
            })
            .build()
            .unwrap();
        let call = vm.run(&program, "main", vec![]).unwrap();
        // Held unanswered until the run ends.
        let _reply = replies.recv().unwrap();
        vm.interrupt();
        call.wait()
    };
    // One for the host call and one for catching the interrupt.
    assert_eq!(run(2), Ok(Value::Int(1)));
    exceeded(run(1), "fuel");
}

#[test]
fn host_charge_returns_the_result_before_the_host_continues() {
    let program = compile_host(
        "from host import work\nfn main() -> int { return work() }",
        "work",
        sig([], Type::Int),
    )
    .unwrap();
    let run = |fuel| {
        let (charged, received) = std::sync::mpsc::channel();
        let vm = VirtualMachine::builder()
            .bind("std", HostModule::new().bind("task", Library::Task))
            .bind(
                "host",
                HostModule::new().function("work", sig([], Type::Int), move |caller, _| {
                    charged.send(caller.charge(2)).unwrap();
                    Ok(Value::Int(7))
                }),
            )
            .workers(1)
            .limits(Limits {
                fuel: Some(fuel),
                ..Limits::default()
            })
            .build()
            .unwrap();
        let result = vm.run(&program, "main", vec![]).unwrap().wait();
        (received.try_recv().unwrap(), result)
    };
    let (charge, result) = run(2);
    assert!(charge.unwrap_err().contains("fuel limit exceeded"));
    exceeded(result, "fuel");
    assert_eq!(run(4), (Ok(()), Ok(Value::Int(7))));
}

/// Host functions spend fuel on their own work with `charge`.
#[test]
fn hosts_charge_fuel() {
    let program = compile_host(
        "from host import work
         from std import task
         fn main(units: int) -> int { return work(units) }
         fn twice(units: int) -> int {
             a = task.start(main, units)
             return work(units) + a.wait()
         }",
        "work",
        sig([Type::Int], Type::Int),
    )
    .unwrap();
    let vm = |mode, fuel: Option<u64>| {
        VirtualMachine::builder()
            .bind("std", HostModule::new().bind("task", Library::Task))
            .bind(
                "host",
                HostModule::new().function("work", sig([Type::Int], Type::Int), |call, args| {
                    let [Value::Int(units)] = args else {
                        unreachable!()
                    };
                    call.charge(*units as u64)?;
                    Ok(Value::Int(*units))
                }),
            )
            .fuel_mode(mode)
            .limits(Limits {
                fuel,
                ..Limits::default()
            })
            .build()
            .unwrap()
    };
    let limited = vm(FuelMode::Instructions, Some(1_000));
    let run = |name: &str, units: i64| {
        limited
            .run(&program, name, vec![Value::Int(units)])
            .unwrap()
            .wait()
    };
    assert_eq!(run("main", 900), Ok(Value::Int(900)));
    assert_eq!(run("twice", 450), Ok(Value::Int(900)));
    let error = run("main", 2_000).unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::LimitExceeded));
    assert!(
        error
            .message
            .ends_with("fuel limit exceeded (1,000 of 1,000)"),
        "{error}"
    );
    exceeded(run("twice", 600), "fuel");
    // Without a fuel limit, charging always succeeds.
    let unlimited = vm(FuelMode::ControlFlow, None);
    let call = unlimited.run(&program, "main", vec![Value::Int(1 << 40)]);
    assert_eq!(call.unwrap().wait(), Ok(Value::Int(1 << 40)));

    let twice = |fuel| {
        vm(FuelMode::ControlFlow, Some(fuel))
            .run(&program, "twice", vec![Value::Int(1)])
            .unwrap()
            .wait()
    };
    assert_eq!(twice(5), Ok(Value::Int(2)));
    exceeded(twice(4), "fuel");
}

/// A long-running host function can charge as it goes, from its own thread,
/// and stop when the run is out of fuel; the run fails whatever it replies.
#[test]
fn hosts_charge_fuel_as_they_go() {
    let program = compile_host(
        "from host import crunch\nfn main() -> int { return crunch() }",
        "crunch",
        sig([], Type::Int),
    )
    .unwrap();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new().function_async("crunch", sig([], Type::Int), |_, reply| {
                std::thread::spawn(move || {
                    let mut steps = 0;
                    while reply.caller().charge(100).is_ok() {
                        steps += 1;
                    }
                    // Once the run has failed, every charge fails.
                    assert!(reply.caller().charge(1).is_err());
                    reply.send(Ok(Value::Int(steps)));
                });
            }),
        )
        .limits(Limits {
            fuel: Some(10_000),
            ..Limits::default()
        })
        .build()
        .unwrap();
    let error = vm
        .run(&program, "main", vec![])
        .unwrap()
        .wait()
        .unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::LimitExceeded));
    assert!(
        error
            .message
            .ends_with("fuel limit exceeded (10,000 of 10,000)"),
        "{error}"
    );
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

const STRINGS: &str = r#"
(version 3)
; Makes `n` strings of a hundred bytes, keeping them in a list if `keep`.
(func strings (params int bool) (returns int) (registers 6)
  (load_string r2 "0123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456")
  (new_list r3 str r0 0)
  (load_int r4 0)
  (label top)
  (jump_ge_int r4 r0 done)
  (to_string r5 r4)
  (add r5 r2 r5)
  (jump_unless r1 next)
  (append r3 r5)
  (label next)
  (add_int_const r4 r4 1)
  (jump top)
  (label done)
  (ret r4))
"#;

#[test]
fn freed_strings_stop_counting_against_memory() {
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .limits(Limits {
            memory: Some(100_000),
            ..Limits::default()
        })
        .build()
        .unwrap();
    let strings = (vm, Module::from_text(STRINGS).unwrap());
    let args = |keep| vec![Value::Int(10_000), Value::Bool(keep)];
    assert_eq!(
        run(&strings, "strings", args(false)),
        Ok(Value::Int(10_000))
    );
    exceeded(run(&strings, "strings", args(true)), "memory");
}

#[test]
fn shared_strings_count_only_while_reachable_from_the_fiber() {
    let program = compile_host(
        r#"
        from host import cached
        from std import task

        fn greeting() -> str {
            return "Hello from the worker. This is a single shared constant string."
        }

        fn task_results(n: int) -> int {
            i = 0
            while i < n {
                reply = task.start(greeting)
                message = reply.wait()
                i += 1
            }
            return i
        }

        fn cached_results(n: int, keep: bool) -> int {
            seen: map[str, int] = {}
            i = 0
            while i < n {
                key = cached(i)
                if keep { seen[key] = i }
                i += 1
            }
            return i
        }
        "#,
        "cached",
        sig([Type::Int], Type::Str),
    )
    .unwrap();
    let cache: Vec<Value> = (0..100).map(|i| Value::from(format!("{i:0128}"))).collect();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new().function("cached", sig([Type::Int], Type::Str), move |_, args| {
                let [Value::Int(index)] = args else {
                    unreachable!()
                };
                Ok(cache[*index as usize].clone())
            }),
        )
        .workers(1)
        .limits(Limits {
            memory: Some(4_096),
            ..Limits::default()
        })
        .build()
        .unwrap();
    let vm = loaded(vm, program);
    assert_eq!(
        run(&vm, "task_results", vec![Value::Int(100)]),
        Ok(Value::Int(100))
    );
    assert_eq!(
        run(
            &vm,
            "cached_results",
            vec![Value::Int(100), Value::Bool(false)]
        ),
        Ok(Value::Int(100))
    );
    exceeded(
        run(
            &vm,
            "cached_results",
            vec![Value::Int(30), Value::Bool(true)],
        ),
        "memory",
    );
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
        "(version 3) (import host.boom (params) (returns int))
         (import host.silent (params) (returns int))
         (func boom_once (params) (returns int) (registers 1) (call_host r0 host.boom r0 0) (ret r0))
         (func wait (params) (returns int) (registers 1) (call_host r0 host.silent r0 0) (ret r0))",
    )
    .unwrap();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new()
                .function("boom", sig([], Type::Int), |_, _| panic!("kaboom"))
                .function_async("silent", sig([], Type::Int), |_, reply| {
                    std::mem::forget(reply)
                }),
        )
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
            "boom_once instruction 0: host.boom ended without replying"
        );
    }
    let error = run(&vm, "wait", vec![]).unwrap_err();
    assert_eq!(error.value, Value::Error(ErrorKind::HostError));
    assert_eq!(
        error.message,
        "wait instruction 0: host.silent did not reply within 50ms"
    );
}

#[test]
fn host_times_per_function() {
    let program = Module::from_text(
        "(version 3) (import host.slow (params) (returns int))
         (import host.quick (params) (returns int))
         (func call_slow (params) (returns int) (registers 1) (call_host r0 host.slow r0 0) (ret r0))
         (func call_quick (params) (returns int) (registers 1) (call_host r0 host.quick r0 0) (ret r0))",
    )
    .unwrap();
    let vm = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new()
                .function_async("slow", sig([], Type::Int), |_, reply| {
                    std::mem::forget(reply)
                })
                .function_async("quick", sig([], Type::Int), |_, reply| {
                    std::mem::forget(reply)
                }),
        )
        .limits(Limits {
            host_time: Some(Duration::from_millis(300)),
            host_times: [("host.quick".to_string(), Duration::from_millis(20))].into(),
            ..Limits::default()
        })
        .build()
        .unwrap();
    let vm = loaded(vm, program);
    let message = |name| run(&vm, name, vec![]).unwrap_err().message;
    assert_eq!(
        message("call_quick"),
        "call_quick instruction 0: host.quick did not reply within 20ms"
    );
    assert_eq!(
        message("call_slow"),
        "call_slow instruction 0: host.slow did not reply within 300ms"
    );

    let unknown = VirtualMachine::builder()
        .bind("std", HostModule::new().bind("task", Library::Task))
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
            "(version 3) (func retry (params) (returns int) (registers 1)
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
        let vm = VirtualMachine::builder()
            .bind("std", HostModule::new().bind("task", Library::Task))
            .limits(limits)
            .build()
            .unwrap();
        let vm = loaded(vm, program());
        exceeded(run(&vm, "retry", vec![]), limit);
    }
}

const HEAP: &str = r#"
(version 3)
(import host.big (params) (returns list[int]))

; Leaves garbage near the memory limit, so storing the host's list collects.
(func collect_on_import (params) (returns int) (registers 4)
  (load_int r0 0)
  (label top)
  (new_list r1 int r0 1)
  (add_int_const r0 r0 1)
  (lt_int_const r2 r0 4000)
  (jump_if r2 top)
  (call_host r1 host.big r0 0)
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
        .bind("std", HostModule::new().bind("task", Library::Task))
        .bind(
            "host",
            HostModule::new().function("big", sig([], Type::List(Box::new(Type::Int))), |_, _| {
                Ok(Value::List(std::sync::Arc::new(
                    (0..1000).map(Value::Int).collect(),
                )))
            }),
        )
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
