"""Drives a call that can be suspended, from asyncio."""

import asyncio
import contextvars
import functools


async def call_async(call, executor, timeout):
    """Runs `call` to its end.

    Each `step` runs the program on one of the executor's threads, until it
    ends, has had its turn, or calls an `async def` function. Those run here,
    in the caller's own task, and take no thread while they wait, as does the
    call's wait for its turn.
    """
    loop = asyncio.get_running_loop()
    context = contextvars.copy_context()
    deadline = loop.time() + timeout
    limit = asyncio.timeout_at(deadline)
    turn = asyncio.Event()

    async def wait_for_turn():
        await turn.wait()
        turn.clear()

    call.drive(functools.partial(loop.call_soon_threadsafe, turn.set), wait_for_turn)
    result = error = None
    try:
        async with limit:
            while loop.time() < deadline and not limit.expired():
                run = functools.partial(context.run, call.step, result, error)
                call.queue()
                step = await loop.run_in_executor(executor, run)
                if loop.time() >= deadline:
                    break
                result = error = None
                if step is None:
                    continue
                function, value = step
                if function is None:
                    return value
                try:
                    result = await function(*value)
                except Exception as e:  # noqa: BLE001 - the program gets it
                    error = e
    except TimeoutError:
        if not limit.expired():
            raise
    finally:
        call.close()
    raise RuntimeError("the call timed out while it waited")
