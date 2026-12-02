"""Tracking-log persistence shared by the real low-level servers.

Two modes:
  - single file (default): the whole run is dumped to --log_path on exit.
  - split (--log_split):   --log_path is a DIRECTORY; every high-level playback
    session (Start -> Stop, i.e. Redis playback_active_g1 1 -> 0) is written to
    its own <idx>_<clip>.npz as soon as it ends, so a 100-clip replay batch runs
    with both servers left up. The clip name comes from Redis playback_name_g1,
    set by server_high_level_globalpose.py before it raises playback_active_g1.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path

import numpy as np

PLAYBACK_NAME_KEY = "playback_name_g1"
# A session ends only after this many consecutive inactive steps (0.2 s @ 50 Hz),
# so one failed/flickering playback_active_g1 read can't split a clip in two.
# Must stay well below the high-level's 2 s default-pose transition after Stop.
STOP_DEBOUNCE_STEPS = 10


def stack_frames(buf: list[dict]) -> dict[str, np.ndarray]:
    """List of per-step records -> dict of stacked arrays (one row per step)."""
    return {k: np.stack([f[k] for f in buf], axis=0) if isinstance(buf[0][k], np.ndarray)
            else np.asarray([f[k] for f in buf])
            for k in buf[0].keys()}


def unique_path(path: Path) -> Path:
    """Normalize to the on-disk .npz name and never clobber an existing file.

    np.savez appends ".npz" when the name lacks it, so the exists() guard must
    check the real name. On collision append a timestamp (plus a counter on a
    same-second collision): np.savez truncates in place, no recovery.
    """
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    if not path.exists():
        return path
    ts = time.strftime("%Y%m%d_%H%M%S")
    candidate = path.with_name(f"{path.stem}_{ts}{path.suffix}")
    n = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{ts}_{n}{path.suffix}")
        n += 1
    return candidate


def save_frames(path: str | Path, buf: list[dict]) -> Path:
    """Stack and write one log file; returns the path actually written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = stack_frames(buf)
    path = unique_path(path)
    np.savez(str(path), **out)
    return path


def safe_name(raw: bytes | str | None) -> str:
    """Redis clip name -> filesystem-safe stem."""
    if raw is None:
        return "session"
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    return name[:120] or "session"


class SessionLogSplitter:
    """Cuts the tracking log at playback-session boundaries.

    Call update() once per control step with the playback flag BEFORE appending
    that step's record. Saving runs on a worker thread: stacking + savez of a
    long clip takes tens of ms, which must not stall the 50 Hz loop on the real
    robot. close() flushes an interrupted session and waits for pending writes.
    """

    def __init__(self, log_dir: str | Path, redis_client,
                 stop_debounce: int = STOP_DEBOUNCE_STEPS) -> None:
        self.log_dir = Path(log_dir)
        if self.log_dir.suffix == ".npz":
            raise ValueError(f"--log_split expects a directory, got {log_dir}")
        if redis_client is None:
            raise ValueError("--log_split needs Redis (sessions are cut on playback_active_g1)")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.redis_client = redis_client
        self.stop_debounce = stop_debounce
        self._active = False      # a session is open
        self._inactive = 0        # consecutive inactive steps while open
        self._name = "session"
        # Continue numbering after files from an earlier server run in the same dir.
        prefixes = [int(m.group(1)) for p in self.log_dir.glob("*.npz")
                    if (m := re.match(r"(\d+)_", p.name))]
        self._idx = max(prefixes, default=0)
        self._threads: list[threading.Thread] = []

    def _read_name(self) -> str:
        try:
            return safe_name(self.redis_client.get(PLAYBACK_NAME_KEY))
        except Exception as e:
            print(f"[log] failed to read {PLAYBACK_NAME_KEY}: {e}")
            return "session"

    def _next_path(self, suffix: str = "") -> Path:
        self._idx += 1
        return self.log_dir / f"{self._idx:03d}_{self._name}{suffix}.npz"

    @staticmethod
    def _save(path: Path, buf: list[dict]) -> None:
        try:
            written = save_frames(path, buf)
            print(f"\n[log] wrote session log: {written} ({len(buf)} frames)")
        except Exception as e:
            print(f"\n[log] FAILED to write session log {path}: {e}")

    def update(self, active: bool, buf: list[dict]) -> list[dict]:
        """Returns the buffer to keep appending to (a fresh one after a cut)."""
        if active:
            if not self._active:
                self._name = self._read_name()
                self._active = True
            self._inactive = 0
        elif self._active:
            self._inactive += 1
            if self._inactive >= self.stop_debounce:
                self._active = False
                if buf:
                    t = threading.Thread(target=self._save, args=(self._next_path(), buf))
                    t.start()
                    self._threads.append(t)
                    buf = []
        self._threads = [t for t in self._threads if t.is_alive()]
        return buf

    def close(self, buf: list[dict]) -> None:
        """Main-loop exit: save a still-open session as *_partial, join writers."""
        if buf:
            self._save(self._next_path("_partial"), buf)
        for t in self._threads:
            t.join()


if __name__ == "__main__":
    import tempfile

    class _FakeRedis:
        def get(self, key):
            return b"clip/a b.pkl" if key == PLAYBACK_NAME_KEY else None

    def rec(i: int) -> dict:
        return {"t": float(i), "dof_pos": np.full(3, i, dtype=np.float32)}

    with tempfile.TemporaryDirectory() as d:
        s = SessionLogSplitter(d, _FakeRedis(), stop_debounce=2)
        buf: list[dict] = []
        # session 1 (with a 1-step flicker that must NOT cut it), then an interrupted one
        flags = [0, 1, 0, 1, 0, 0, 1, 1]
        for i, f in enumerate(flags):
            buf = s.update(bool(f), buf)
            if f:
                buf.append(rec(i))
        s.close(buf)
        files = sorted(p.name for p in Path(d).glob("*.npz"))
        assert files == ["001_clip_a_b.pkl.npz", "002_clip_a_b.pkl_partial.npz"], files
        a = np.load(Path(d) / files[0])
        assert a["t"].tolist() == [1.0, 3.0] and a["dof_pos"].shape == (2, 3)
        assert np.load(Path(d) / files[1])["t"].tolist() == [6.0, 7.0]
        # Restart in the same dir continues numbering instead of colliding.
        assert SessionLogSplitter(d, _FakeRedis())._idx == 2
    print("session_log_writer self-check OK")
