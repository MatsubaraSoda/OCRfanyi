"""paddle_worker 服务端：常驻加载 PaddleOCR，经本地 TCP 提供 OCR。"""

import ctypes
import ctypes.wintypes
import os
import socket
import threading
import time

import numpy as np

from paddle_worker.engine import PaddleOCREngine
from paddle_worker.protocol import read_msg, write_msg


def _parent_alive(pid: int) -> bool:
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _start_parent_watchdog(parent_pid: int) -> None:
    def _watch():
        while True:
            time.sleep(2.0)
            if not _parent_alive(parent_pid):
                os._exit(0)

    t = threading.Thread(target=_watch, name="parent-watchdog", daemon=True)
    t.start()


def _handle_ocr(engine, header: dict, blob: bytes) -> dict:
    h, w, c = header["h"], header["w"], header["c"]
    dtype = header.get("dtype", "uint8")
    arr = np.frombuffer(blob, dtype=dtype).reshape(h, w, c)
    items = engine.detect_and_recognize(arr)
    resp = [[list(box), text, conf] for box, text, conf in items]
    return {"ok": True, "items": resp}


def _serve_conn(conn: socket.socket, engine) -> bool:
    """处理一个连接的消息循环。返回 True 表示收到 shutdown，需退出进程。"""
    while True:
        header, blob = read_msg(conn)
        cmd = header.get("cmd")
        if cmd == "ocr":
            try:
                write_msg(conn, _handle_ocr(engine, header, blob))
            except Exception as exc:  # noqa: BLE001 — 单条请求失败不应拖垮 worker
                write_msg(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        elif cmd == "ping":
            write_msg(conn, {"ok": True})
        elif cmd == "shutdown":
            write_msg(conn, {"ok": True})
            return True
        else:
            write_msg(conn, {"ok": False, "error": f"unknown cmd: {cmd!r}"})


def serve(parent_pid=None, host: str = "127.0.0.1") -> None:
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    server_sock.bind((host, 0))
    server_sock.listen(1)
    port = server_sock.getsockname()[1]
    print(f"PORT {port}", flush=True)

    if parent_pid:
        _start_parent_watchdog(parent_pid)

    try:
        engine = PaddleOCREngine()
    except Exception as exc:  # noqa: BLE001 — 把初始化失败回传给客户端
        print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
        os._exit(1)

    print("READY", flush=True)

    while True:
        conn, _ = server_sock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            should_exit = _serve_conn(conn, engine)
        except (ConnectionError, OSError):
            # 客户端异常断开（崩溃）：退出，交由 Job Object / 看门狗兜底。
            should_exit = True
        finally:
            try:
                conn.close()
            except OSError:
                pass
        if should_exit:
            break
