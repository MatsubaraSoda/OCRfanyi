# paddle_worker

PaddleOCR GPU 常驻子进程。把 Paddle 推理与主程序（`app.py`）隔离在**不同进程 + 不同虚拟环境**，规避 Paddle 与 PyTorch(EasyOCR) 在同一进程中的 cuDNN 冲突（详见 `.local/Paddle与PyTorch-GPU冲突说明.md`）。

## 角色

- **worker 进程**：运行于 `paddle_worker/.venv`（uv 管理，含 `paddlepaddle-gpu`）。`engine.py` 为唯一 `import paddle` 的模块。
- **客户端**：`src/ocr/paddle_client.py`，运行于主进程 `.venv`，**不** import paddle，仅通过本地 TCP 调用 worker，对外保持 `detect_and_recognize` 契约。

## 启动

由客户端自动拉起，无需手动运行：

```python
from src.ocr.paddle_client import PaddleOCREngine
engine = PaddleOCREngine()
items = engine.detect_and_recognize(bgra_ndarray)  # [((x,y,w,h), text, conf), ...]
engine.close()
```

## 环境安装（仅测 Paddle 时需要）

主项目仍用仓库根目录 `.venv` + `requirements.txt`（EasyOCR）。Paddle worker 依赖在本目录独立管理：

```powershell
cd paddle_worker
uv sync
```

Windows 上 `pyproject.toml` 已显式声明 `nvidia-*-cu12`（Paddle 元数据仅带 Linux 依赖）；首次 `uv sync` 会下载较大 CUDA 运行时包。

## 手动调试

在仓库根目录：

```powershell
.\paddle_worker\.venv\Scripts\python.exe -m paddle_worker --parent-pid 0
```

启动后向 stdout 输出 `PORT <n>`，模型加载完成后输出 `READY`；初始化失败输出 `ERROR <msg>` 并退出码 1。

## 通信协议（127.0.0.1 TCP）

帧格式（大端）：

```
[4 字节 header_len][4 字节 blob_len][header(JSON,utf-8)][blob(raw bytes)]
```

| 请求 header | blob | 响应 header |
|-------------|------|-------------|
| `{"cmd":"ocr","h":H,"w":W,"c":C,"dtype":"uint8"}` | ndarray 原始字节 | `{"ok":true,"items":[[[x,y,w,h],text,conf],...]}` |
| `{"cmd":"ping"}` | 空 | `{"ok":true}` |
| `{"cmd":"shutdown"}` | 空 | `{"ok":true}`（随后进程退出） |

OCR 失败时响应 `{"ok":false,"error":"..."}`。

## 生命周期 / 防孤儿进程

1. **Job Object**（主保险）：客户端创建带 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` 的 Job 并把 worker 加入；主进程崩溃/被结束时，OS 自动杀掉 worker。
2. **父进程看门狗**（次保险）：worker 每 ~2s 检查 `--parent-pid` 是否存活，消失则自退。
3. **优雅关闭**：`app._on_close()` → `engine.close()` 发送 `shutdown`。

## 文件

| 文件 | 作用 |
|------|------|
| `pyproject.toml` / `uv.lock` | Paddle 专用依赖（与主项目 `requirements.txt` 隔离） |
| `__main__.py` | 进程入口；在 import paddle 前设置 Paddle 环境变量；解析 `--parent-pid` |
| `engine.py` | PaddleOCR GPU 推理（mobile 模型、`detect_and_recognize`） |
| `server.py` | 绑定端口、握手、accept 循环、看门狗 |
| `protocol.py` | 帧读写（`write_msg` / `read_msg` / `recv_exact`） |
