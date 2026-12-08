"""Runs examples/host.tv, which calls the Python functions below.

usage: uv run examples/host.py
"""

import asyncio
from pathlib import Path

import torva

HERE = Path(__file__).parent


def log(message: str) -> None:
    """A plain function: runs in the event loop's thread pool."""
    print(f"[torva] {message}")


async def fetch_price(item: str) -> float:
    """An async function: awaited on the event loop."""
    await asyncio.sleep(0.1)
    return {"apple": 0.5, "bread": 2.25}.get(item, 1.0)


async def main() -> None:
    # What host.tv imports: the functions above from host, and Torva's task
    # library as task
    bind = {"host": {"log": log, "fetch_price": fetch_price}, "task": torva.task}
    program = torva.compile((HERE / "host.tv").read_text(), bind)
    vm = torva.VirtualMachine(bind=bind)
    print(await vm.run(program, "total", "apple", "bread"))


asyncio.run(main())
