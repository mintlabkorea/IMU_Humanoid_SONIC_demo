import socket
import threading
import time
import pickle
from typing import Optional, Dict, Any


class TcpIMUClient:
    """
    Minimal receiver for xsens_server.py streams.
    - UDP: bind to host/port and store the latest pickled frame list.
    - TCP: listen on host/port, accept one sender, then read pickled frames.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8765, *, tcp: bool = False):
        self.host = host
        self.port = port
        self.tcp = tcp
        self._sock: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._rx_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._latest: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()

    def connect(self):
        if self._rx_thread and self._rx_thread.is_alive():
            return
        proto = socket.SOCK_STREAM if self.tcp else socket.SOCK_DGRAM
        self._sock = socket.socket(socket.AF_INET, proto)
        self._sock.settimeout(0.5)

        if self.tcp:
            self._sock.bind((self.host, self.port))
            self._sock.listen(1)
        else:
            # Increase UDP receive buffer to prevent packet loss
            # Default is usually 128KB - increase to 2MB
            try:
                self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
                actual_size = self._sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
                print(f"[TcpIMUClient] UDP receive buffer: {actual_size // 1024} KB")
            except Exception as e:
                print(f"[TcpIMUClient] Could not set UDP buffer size: {e}")
            self._sock.bind((self.host, self.port))

        self._stop.clear()
        self._rx_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._rx_thread.start()

    def close(self):
        self._stop.set()
        if self._rx_thread and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=1.0)
        for s in (self._conn, self._sock):
            try:
                if s:
                    s.close()
            except Exception:
                pass

    def _recv_loop(self):
        if self.tcp:
            try:
                conn, _ = self._sock.accept()
                conn.settimeout(0.5)
                self._conn = conn
            except Exception:
                return
            recv_fn = lambda: conn.recv(65535)
        else:
            recv_fn = lambda: self._sock.recvfrom(65535)[0]

        while not self._stop.is_set():
            try:
                raw = recv_fn()
                if not raw:
                    continue
                frame = pickle.loads(raw)
                if not isinstance(frame, list):
                    continue
                pkt = {"frames": frame, "ts": time.time()}
                with self._lock:
                    self._latest = pkt
            except (socket.timeout, BlockingIOError):
                continue
            except Exception:
                # best-effort; keep listening
                continue

    def get_latest(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        start = time.time()
        while True:
            with self._lock:
                if self._latest is not None:
                    return self._latest
            if timeout is not None and (time.time() - start) > timeout:
                return None
            time.sleep(0.01)
