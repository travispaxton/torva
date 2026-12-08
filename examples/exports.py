"""Compiles a module to bytecode, checks it on load, and calls its functions
like Python functions, logging every instruction the VM runs.

usage: uv run examples/exports.py
"""

import asyncio
import logging

import torva


def add(a: int, b: int) -> int: ...


def both(a: int, b: int) -> int: ...


def sub(a: int, b: int) -> int:
    return a - b


# Compile a module, requiring it to define add and both with these signatures
BYTECODE = torva.compile(
    """
    from host import sub
    import task

    fn add(a: int, b: int) -> int {
        return sub(a, b)
    }

    // Runs add both ways round in parallel tasks and sums the results
    fn both(a: int, b: int) -> int {
        first = task.start(add, a, b)
        second = task.start(add, b, a)
        return first.wait() + second.wait()
    }
    """,
    bind={"host": {"sub": sub}, "task": torva.task},
    exports={"add": add, "both": both},
).to_bytes()


async def main() -> None:
    # Load bytecode from a file, database, cache, etc.
    program = torva.Module.from_bytes(BYTECODE)

    # Verify that the module still defines add and both with these signatures
    program.check({"add": add, "both": both})

    # Log every instruction the VM runs
    logging.basicConfig(level=logging.DEBUG, format="%(name)s: %(message)s")
    logger = logging.getLogger("torva")

    # A VM binds what the modules it runs import: the host's sub, and Torva's
    # task library
    vm = torva.VirtualMachine(
        bind={"host": {"sub": sub}, "task": torva.task},
        logger=logger,
        trace=True,
        cores=4,
    )

    # Bind the module's add to a Python variable, typed by the add stub
    guest_add = vm.function(program, "add", add)
    print(await guest_add(2, 3))

    # both starts two tasks and waits for them
    guest_both = vm.function(program, "both", both)
    print(await guest_both(2, 3))


if __name__ == "__main__":
    asyncio.run(main())
