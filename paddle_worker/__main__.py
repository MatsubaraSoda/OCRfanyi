"""paddle_worker 进程入口：python -m paddle_worker --parent-pid <pid>

必须在 import paddle / paddleocr 之前设置 Paddle 环境变量，因此环境变量写在最顶部。
"""

import argparse
import os

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")


def main() -> None:
    parser = argparse.ArgumentParser(prog="paddle_worker")
    parser.add_argument("--parent-pid", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    from paddle_worker.server import serve

    serve(parent_pid=args.parent_pid, host=args.host)


if __name__ == "__main__":
    main()
