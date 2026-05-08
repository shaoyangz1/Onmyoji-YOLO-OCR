import cv2
import easyocr
import numpy as np
import torch

from settings import settings


class OcrReader:
    """EasyOCR 包装:跑识别 / 在结果中按目标筛选,不掺任何游戏业务逻辑。"""

    def __init__(self, conf: float = settings.ocr_conf):
        """加载 EasyOCR 中英简模型(GPU)并设定文本识别置信度阈值。"""
        self.reader = easyocr.Reader(["ch_sim", "en"], gpu=torch.cuda.is_available())
        self.conf = conf

    def filter(
        self,
        results: list,
        img_shape: tuple[int, int],
        target: str,
        conf: float | None = None,
        region: tuple[float, float, float, float] | None = None,
    ) -> dict | None:
        """在 OCR 结果中按文本子串 / 置信度 / 区域筛选,返回最高分匹配;`conf=None` 时用 `self.conf`。"""
        threshold = self.conf if conf is None else conf
        h, w = img_shape
        best = None
        for box, text, score in results:
            if target not in text or score < threshold:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            cx = int(np.mean(xs))
            cy = int(np.mean(ys))
            if region is not None:
                x0, y0, x1, y1 = region
                if not (w * x0 <= cx <= w * x1 and h * y0 <= cy <= h * y1):
                    continue
            if best is None or score > best["score"]:
                best = {"text": text, "score": score, "cx": cx, "cy": cy}
        return best

    def find(
        self,
        img: np.ndarray,
        target: str,
        conf: float | None = None,
        region: tuple[float, float, float, float] | None = None,
    ) -> dict | None:
        """对 img 跑 OCR,返回包含 `target` 子串的最高分匹配(无则 None);`conf=None` 时用 `self.conf`。"""
        results = self.reader.readtext(img)
        return self.filter(results, img.shape[:2], target, conf, region)

    def find_template(
        self,
        img: np.ndarray,
        template: np.ndarray,
        conf: float | None = None,
        region: tuple[float, float, float, float] | None = None,
    ) -> dict | None:
        """在 img 中模板匹配 template(TM_CCOEFF_NORMED),返回 `{score, cx, cy}` 或 None;`conf=None` 时用 `self.conf`,region 用图像分数坐标限定搜索范围。"""
        threshold = self.conf if conf is None else conf
        h, w = img.shape[:2]
        th, tw = template.shape[:2]

        if region is not None:
            x0, y0, x1, y1 = region
            rx0, ry0 = int(w * x0), int(h * y0)
            rx1, ry1 = int(w * x1), int(h * y1)
            roi = img[ry0:ry1, rx0:rx1]
        else:
            roi = img
            rx0, ry0 = 0, 0

        if roi.shape[0] < th or roi.shape[1] < tw:
            return None

        result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < threshold:
            return None

        cx = rx0 + max_loc[0] + tw // 2
        cy = ry0 + max_loc[1] + th // 2
        return {"score": float(max_val), "cx": int(cx), "cy": int(cy)}
