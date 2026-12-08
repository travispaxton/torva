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
| Fuel, below | `fuel=` | `fuel` |
| Wall-clock seconds | `time=` | `time` |
| Bytes of registers in use and of strings, lists, maps and records held | `memory=` | `memory` |
| Tasks running at once (more wait to start) | `tasks=` | `tasks` |
| Fibers running at once, which caps the cores used | `cores=` | `cores` |
| Seconds a host function may take to reply | `host_time=`, `host_times={name: s}` | `host_time`, `host_times` |

```python
vm = torva.VirtualMachine(
    bind=...,
    fuel=10_000_000,
    time=2.0,
    memory=64 << 20,
    cores=2,
    host_times={"host.fetch_price": 1.0},
)
```

```rust
let vm = VirtualMachine::builder()
    .limits(Limits { fuel: Some(10_000_000), cores: Some(2), ..Limits::default() })
    .build()?;
```

The VM's fuel mode sets how guest work spends fuel. Fuel metering is off
when the fuel limit is unset.

| Python `fuel_mode=` | Rust `Builder::fuel_mode` | What spends one unit |
|---|---|---|
| `"instructions"` (default) | `FuelMode::Instructions` | Each instruction, prepaid at block entry |
| `"control_flow"` | `FuelMode::ControlFlow` | Each taken jump, guest call, task start, host call, or exception caught while executing an instruction |

In instruction mode, entering a block pays for all its instructions up to
and including the next jump, call, return or throw. A run without enough
fuel for a block ends before entering it. An error partway through the block
leaves the full charge in place.

In control-flow mode, a host call or task start pays once even if it has to
wait. Straight-line instructions and returns can run with zero fuel left.
Choose the fuel limit in units of the selected mode. Use `memory` and
`time` to bound resource use within an instruction.

A host function can charge fuel for its own work, so a slow one counts
against the limit too: `torva.charge(n)` in Python, `caller.charge(n)` in
Rust. Host charges and VM instructions draw from the same balance across
all tasks in the run. If the balance cannot cover a charge, the charge
fails immediately and the run fails with `LimitExceeded`.

Memory counts 16 bytes for each register a call holds, until it returns;
lists, maps and records in the fiber's heap, 32 bytes each plus 16 for each
item or field, or 40 for each map entry, growing as items are added; and
the length of each string the program builds. Values the host passes in or
returns, strings inside them included, count the same once copied in. A
fiber counts each tracked string once while it can reach it. The garbage
collector reclaims unreachable objects and string charges before refusing
an allocation. What a fiber holds stops counting when it ends.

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
