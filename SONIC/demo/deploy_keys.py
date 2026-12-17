#!/usr/bin/env python3
"""Run the SONIC deploy binary behind a keyboard filter that makes stopping hard to get wrong.

The binary stops safely (damping command, then exit) only on the letter `o`. Anything else an
operator tries in a hurry is ignored or worse: Ctrl+C and closing the window kill it WITHOUT a
damping command, the digit `0` does nothing, and `t` plays a bundled one-leg-jump clip.

    python3 deploy_keys.py ./target/release/g1_deploy_onnx_ref <args...>

- sent as `o`: o O 0, the same key with the Korean layout active, Ctrl+C, window close, SIGTERM
- passed through: ] Enter i q e f
- Ctrl+\\ kills the binary without damping (last resort if `o` gets no reaction)
- everything else is dropped
"""
import os
import pty
import select
import signal
import sys
import termios
import tty
from types import FrameType
from typing import List, Optional

STOP = b"o"
STOP_CHARS = set("oO0ㅐㅒ\x03")
PASS_CHARS = set("]\r\niIqQeEfF\x1c")


def filter_keys(text: str) -> bytes:
    """Map typed characters to what the deploy binary should receive. A stop discards the rest."""
    if STOP_CHARS & set(text):
        return STOP
    return "".join(ch for ch in text if ch in PASS_CHARS).encode()


def send(master: int, keys: bytes) -> None:
    """Type keys into the binary's terminal; ignored if it has already exited."""
    try:
        os.write(master, keys)
    except OSError:
        pass


def relay(master: int) -> None:
    """Copy terminal -> filter -> binary and binary -> terminal until the binary exits."""
    stdin, stdout = sys.stdin.fileno(), sys.stdout.fileno()
    sources = [master, stdin]
    stdout_open = True
    while True:
        ready, _, _ = select.select(sources, [], [])
        if stdin in ready:
            try:
                typed = os.read(stdin, 1024)
            except OSError:
                typed = b""
            if not typed:  # the window was closed
                sources.remove(stdin)
            send(master, filter_keys(typed.decode(errors="ignore")) if typed else STOP)
        if master in ready:
            try:
                output = os.read(master, 65536)
            except OSError:  # EIO: the binary exited
                return
            if not output:
                return
            if stdout_open:
                try:
                    os.write(stdout, output)
                except OSError:
                    stdout_open = False  # keep going: the stop must still reach the binary


def run(argv: List[str]) -> int:
    """Run argv on its own pty. Returns its exit code (128 + signal if it was killed)."""
    # Must be in place before the binary starts: a signal in between would orphan a moving robot.
    master = -1
    stop_requested = False

    def request_stop(_signum: int, _frame: Optional[FrameType]) -> None:
        nonlocal stop_requested
        stop_requested = True
        if master >= 0:
            send(master, STOP)

    for signum in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, request_stop)

    pid, fd = pty.fork()
    if pid == 0:
        for signum in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, signal.SIG_DFL)
        try:
            os.execvp(argv[0], argv)
        except OSError as error:
            print(f"cannot start {argv[0]}: {error}", flush=True)
            os._exit(127)
    master = fd
    if stop_requested:
        send(master, STOP)

    saved = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    try:
        if saved is not None:
            tty.setraw(sys.stdin)
        relay(master)
    finally:
        if saved is not None:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved)
            except termios.error:
                pass  # the window is gone
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    return code if code >= 0 else 128 - code


def _self_check() -> None:
    for key in ("o", "O", "0", "ㅐ", "ㅒ", "\x03", "]o", "ㅐ\r"):
        assert filter_keys(key) == STOP, key
    assert filter_keys("]") == b"]" and filter_keys("\r") == b"\r" and filter_keys("i") == b"i"
    assert filter_keys("tTnNpPrR\x1a hello".replace("o", "").replace("e", "")) == b""
    print("deploy_keys self-check OK")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--selftest":
        _self_check()
    else:
        sys.exit(run(sys.argv[1:]))
