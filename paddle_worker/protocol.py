"""paddle_worker 与主进程之间的本地 TCP 帧协议。

帧格式（大端）：
    [4 字节 header_len][4 字节 blob_len][header(JSON, utf-8)][blob(raw bytes)]

- 控制消息：blob 为空。
- OCR 请求：header 描述图像 shape/dtype，blob 为 ndarray 原始字节。
"""

import json
import socket
import struct

_HEADER = struct.Struct(">II")


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """从 socket 精确读取 n 字节，连接中断时抛 ConnectionError。"""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket 在读取完整帧前关闭")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def write_msg(sock: socket.socket, header: dict, blob: bytes = b"") -> None:
    hb = json.dumps(header, ensure_ascii=False).encode("utf-8")
    sock.sendall(_HEADER.pack(len(hb), len(blob)) + hb + blob)


def read_msg(sock: socket.socket):
    """返回 (header: dict, blob: bytes)。"""
    h_len, b_len = _HEADER.unpack(recv_exact(sock, _HEADER.size))
    header = json.loads(recv_exact(sock, h_len).decode("utf-8"))
    blob = recv_exact(sock, b_len) if b_len else b""
    return header, blob
