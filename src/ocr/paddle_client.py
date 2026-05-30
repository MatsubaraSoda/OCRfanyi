"""PaddleOCR 客户端：在主进程（.venv）中拉起 paddle_worker/.venv 的 paddle_worker，
经本地 TCP 调用，保持与 EasyOCREngine 一致的契约：

    engine = PaddleOCREngine(lang_list=...)
    items = engine.detect_and_recognize(bgra_ndarray)  # [((x,y,w,h), text, conf), ...]

本模块不 import paddle / paddleocr，避免与主进程内其它框架（如 PyTorch）的 GPU 库冲突。
"""

import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from paddle_worker.protocol import read_msg, write_msg

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKER_PY = _REPO_ROOT / "paddle_worker" / ".venv" / "Scripts" / "python.exe"

_READY_TIMEOUT = 90.0   # 首次加载模型可能较慢
_OCR_TIMEOUT = 30.0
_CONNECT_RETRIES = 50


def _worker_env() -> dict:
    """子进程 PATH：优先 paddle_worker 的 CUDA DLL，去掉主项目 .venv 里的 PyTorch/nvidia 路径。"""
    env = os.environ.copy()
    worker_site = _WORKER_PY.parent.parent / "Lib" / "site-packages"
    prepend = []
    paddle_libs = worker_site / "paddle" / "libs"
    if paddle_libs.is_dir():
        prepend.append(str(paddle_libs))
    nvidia_root = worker_site / "nvidia"
    if nvidia_root.is_dir():
        for sub in nvidia_root.iterdir():
            bin_dir = sub / "bin"
            if bin_dir.is_dir():
                prepend.append(str(bin_dir))

    kept = []
    for part in env.get("PATH", "").split(os.pathsep):
        if not part:
            continue
        norm = part.replace("\\", "/").lower()
        if ".venv/" in norm and "paddle_worker/" not in norm and (
            "/nvidia/" in norm or norm.endswith("/scripts")
        ):
            continue
        kept.append(part)
    if prepend:
        env["PATH"] = os.pathsep.join(prepend + kept)
    return env


class PaddleOCREngine:
    def __init__(self, lang_list=None):
        # lang_list 仅为对齐 EasyOCREngine 构造签名；PP-OCRv5 单模型支持中日英，不传给 worker。
        if not _WORKER_PY.is_file():
            raise FileNotFoundError(
                f"未找到 Paddle worker 解释器: {_WORKER_PY}\n"
                "请在 paddle_worker 目录执行: cd paddle_worker && uv sync（见 paddle_worker/README.md）。"
            )

        self._lock = threading.Lock()
        self._closed = False
        self._sock = None
        self._job = None
        self._line_q: "queue.Queue" = queue.Queue()

        self._proc = subprocess.Popen(
            [str(_WORKER_PY), "-m", "paddle_worker", "--parent-pid", str(os.getpid())],
            cwd=str(_REPO_ROOT),
            env=_worker_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        threading.Thread(target=self._read_stdout, daemon=True).start()
        self._assign_job_object()

        try:
            port_line = self._wait_for_line("PORT ", _READY_TIMEOUT)
            port = int(port_line.split(None, 1)[1])
            self._wait_for_line("READY", _READY_TIMEOUT)
            self._connect(port)
        except Exception:
            self.close()
            raise

    # ── worker 启动握手 ─────────────────────────────────────────────
    def _read_stdout(self):
        try:
            for line in self._proc.stdout:
                self._line_q.put(line.rstrip("\r\n"))
        finally:
            self._line_q.put(None)  # EOF 哨兵

    def _wait_for_line(self, prefix: str, timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"等待 worker 输出 {prefix!r} 超时")
            try:
                line = self._line_q.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(f"等待 worker 输出 {prefix!r} 超时")
            if line is None:
                raise RuntimeError("paddle worker 进程在就绪前退出")
            if line.startswith("ERROR"):
                raise RuntimeError(f"paddle worker 初始化失败: {line}")
            if line.startswith(prefix):
                return line

    def _connect(self, port: int):
        last_err = None
        for _ in range(_CONNECT_RETRIES):
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._sock = sock
                return
            except OSError as exc:
                last_err = exc
                time.sleep(0.1)
        raise ConnectionError(f"无法连接 paddle worker (127.0.0.1:{port}): {last_err}")

    # ── Windows Job Object：主进程结束时连带杀掉 worker ──────────────
    def _assign_job_object(self):
        try:
            import win32job

            job = win32job.CreateJobObject(None, "")
            info = win32job.QueryInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation
            )
            info["BasicLimitInformation"]["LimitFlags"] |= (
                win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            win32job.SetInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation, info
            )

            import win32api
            import win32con

            handle = win32api.OpenProcess(
                win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE,
                False,
                self._proc.pid,
            )
            win32job.AssignProcessToJobObject(job, handle)
            self._job = job  # 持有句柄；本进程退出时自动 close → 触发 kill
        except Exception:
            # 失败则退回到 worker 父进程看门狗 + close() 中的 terminate。
            self._job = None

    # ── OCR 契约 ───────────────────────────────────────────────────
    def detect_and_recognize(self, image: np.ndarray):
        """输入区域截图 (H,W,4) BGRA，返回 [((x,y,w,h), text, conf), ...]。"""
        arr = np.ascontiguousarray(image)
        h, w = arr.shape[0], arr.shape[1]
        c = arr.shape[2] if arr.ndim == 3 else 1
        header = {"cmd": "ocr", "h": h, "w": w, "c": c, "dtype": str(arr.dtype)}

        with self._lock:
            if self._closed or self._sock is None:
                raise RuntimeError("paddle worker 已关闭")
            self._sock.settimeout(_OCR_TIMEOUT)
            write_msg(self._sock, header, arr.tobytes())
            resp, _ = read_msg(self._sock)

        if not resp.get("ok"):
            raise RuntimeError(f"paddle worker OCR 失败: {resp.get('error')}")
        return [((x, y, bw, bh), text, conf) for (x, y, bw, bh), text, conf in resp["items"]]

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._sock is not None:
                try:
                    self._sock.settimeout(2.0)
                    write_msg(self._sock, {"cmd": "shutdown"})
                    read_msg(self._sock)
                except Exception:
                    pass
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

        if self._proc is not None:
            try:
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.terminate()
                except Exception:
                    pass

        if self._job is not None:
            try:
                import win32api

                win32api.CloseHandle(self._job)
            except Exception:
                pass
            self._job = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
