"""PaddleOCR GPU 推理引擎（仅在 paddle_worker 进程内使用，勿被 app.py 直接 import）。"""

import os
import sys

import cv2
import numpy as np
import paddle

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

if not paddle.device.is_compiled_with_cuda():
    raise RuntimeError(
        "需要 GPU 版 PaddlePaddle。安装: "
        "uv pip install paddlepaddle-gpu==3.3.1 "
        "-i https://www.paddlepaddle.org.cn/packages/stable/cu126/"
    )
paddle.set_device("gpu:0")

from paddleocr._pipelines.ocr import PaddleOCR

_MODEL_ROOT = None

DET_MODEL_NAME = "PP-OCRv5_mobile_det"
REC_MODEL_NAME = "PP-OCRv5_mobile_rec"
_REQUIRED_FILES = ("inference.pdiparams", "inference.yml", "config.json")

# Paddle rec_boxes 比 EasyOCR 四边形外接框更矮；放大 h 供主进程 TextRenderer 算字号。
# 标定：.local/demo2.png 上 Easy avg_h≈47.4、Paddle 原始≈31.1。
BBOX_HEIGHT_SCALE = 47.4 / 31.1


def _fit_bbox_for_overlay(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    new_h = max(1, int(round(h * BBOX_HEIGHT_SCALE)))
    y_adj = y - (new_h - h) // 2
    return x, y_adj, w, new_h


def _get_model_root():
    global _MODEL_ROOT
    if _MODEL_ROOT is not None:
        return _MODEL_ROOT
    if getattr(sys, "frozen", False):
        _MODEL_ROOT = os.path.join(sys._MEIPASS, "models", "paddleocr")
    else:
        _MODEL_ROOT = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "paddleocr",
        )
    return _MODEL_ROOT


def _model_ready(name: str) -> bool:
    d = os.path.join(_get_model_root(), name)
    return all(os.path.isfile(os.path.join(d, f)) for f in _REQUIRED_FILES)


class PaddleOCREngine:
    def __init__(self, lang_list=None):
        # lang_list 仅对齐 EasyOCREngine 构造签名；PP-OCRv5 已支持中日英，不传入 Paddle。

        if not (_model_ready(DET_MODEL_NAME) and _model_ready(REC_MODEL_NAME)):
            raise FileNotFoundError(
                f"PaddleOCR 本地模型未就绪，请先下载模型到: {_get_model_root()}"
            )

        root = _get_model_root()
        self._ocr = PaddleOCR(
            device="gpu:0",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
            text_detection_model_name=DET_MODEL_NAME,
            text_detection_model_dir=os.path.join(root, DET_MODEL_NAME),
            text_recognition_model_name=REC_MODEL_NAME,
            text_recognition_model_dir=os.path.join(root, REC_MODEL_NAME),
        )

    def detect_and_recognize(self, image: np.ndarray):
        """输入区域截图 (H,W,4) BGRA，返回 [((x,y,w,h), text, conf), ...]。"""
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        out = []
        for res in self._ocr.predict(bgr):
            for box, text, score in zip(
                res["rec_boxes"], res["rec_texts"], res["rec_scores"]
            ):
                x1, y1, x2, y2 = (int(v) for v in box)
                w, h = x2 - x1, y2 - y1
                x, y, w, h = _fit_bbox_for_overlay(x1, y1, w, h)
                out.append(((x, y, w, h), text, round(score, 4)))

        out.sort(key=lambda item: (item[0][1], item[0][0]))
        return out
