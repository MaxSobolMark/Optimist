"""Ending a serving process that its own threads may be blocking.

Once a policy is built, the interpreter's normal shutdown can wait indefinitely on runtime threads while the process
still holds every TPU chip, which keeps the next server from starting. These helpers end the process without unwinding.
"""

import logging
import os
import sys
import threading
from typing import NoReturn

EXIT_WATCHDOG_SECONDS = 10.0


def arm_exit_watchdog(exit_code: int = 1) -> None:
    """Schedule a hard exit with `exit_code` that fires even if the caller blocks before reaching its own `os._exit`.

    Logging handlers, stream flushes and a dump writer's flush can all wait indefinitely once the runtime is
    wedged; the timer runs on its own daemon thread, so none of them can postpone the exit.
    """
    watchdog = threading.Timer(EXIT_WATCHDOG_SECONDS, os._exit, args=(exit_code,))
    watchdog.daemon = True
    watchdog.start()


def exit_without_unwinding(exit_code: int = 1) -> NoReturn:
    """Terminate this process with `exit_code` without unwinding, since the serving threads may be blocked.

    The watchdog ends the process even if the flushes below block.
    """
    arm_exit_watchdog(exit_code)
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
    logging.shutdown()
    os._exit(exit_code)
