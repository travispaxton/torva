# Sandboxing

A program can only affect the outside world through the host functions it
imports, and only with the declared types: the VM checks a module's types
when it loads, arguments when a host calls in, and each host function's
result when it returns. A module is verified each time it's loaded, whether
it was just compiled or read from storage.

## Limits

Limits cap what each `run` call, together with every task it starts, may
use. None are set unless you set them. Exceeding one raises `LimitExceeded`,
which the program cannot catch; other calls on the same VM are unaffected.

| Limit | Python | Rust (`Limits`) |
|---|---|---|
| Jumps and calls | `fuel=` | `fuel` |
| Wall-clock seconds | `time=` | `time` |
| Bytes of registers in use plus strings created | `memory=` | `memory` |
| Tasks running at once (more wait to start) | `tasks=` | `tasks` |
| Fibers running at once, which caps the cores used | `cores=` | `cores` |
| Seconds a host function may take to reply | `host_time=`, `host_times={name: s}` | `host_time`, `host_times` |

```python
vm = torva.VirtualMachine(
    functions=...,
    fuel=10_000_000,
    time=2.0,
    memory=64 << 20,
    cores=2,
    host_times={"fetch_price": 1.0},
)
```

```rust
let vm = VirtualMachine::builder()
    .limits(Limits { fuel: Some(10_000_000), cores: Some(2), ..Limits::default() })
    .build()?;
```

At the task limit, `task.start` waits for a free slot. If every task is
waiting for one, directly or through a task it waits on, the call raises
`Deadlock`, which the program cannot catch either.

A host function that misses its reply time raises a `HostError` in the
program, which it can catch.

## Failures

- A host function that raises, panics, or drops its `Reply` without
  answering raises a `HostError` in the program.
- A panic inside the VM fails only the fiber it happened in, as an
  `InternalError`; the VM keeps running.
- Typed instructions check their operand types even though the verifier
  proved them, so a verifier bug fails the fiber with an `InternalError`.
  Instruction and register indexes trust the loader's range checks; build
  with the `checked` Cargo feature to check them too.
- Source and modules that nest too deeply are refused, so reading them
  can't exhaust the stack, and a module too large to verify is refused.

## Fuzzing

`fuzz/` holds fuzz tests for the loader, verifier and interpreter, built with
the `checked` feature:

```sh
cargo +nightly fuzz run load       # reading and writing modules in both formats
cargo +nightly fuzz run execute    # running modules under limits
```
