import numpy as np
from ultralytics import YOLO

from lib.models import YoloEnum
from settings import settings


class YoloDetector:
    """封装多类 YOLO 模型推理:加载权重,在截图中按类别检测 UI 按钮(挑战 / 自动),
    返回置信度最高框的中心点,供主循环用作点击坐标或战斗状态判断。"""

    def __init__(
        self,
        model_path: str = settings.yolo_model_path,
        conf: float = settings.yolo_conf,
    ):
        """加载 YOLO 权重,后续供 find / find_challenge / find_auto 调用。"""
        self.yolo = YOLO(settings.root_dir.joinpath(model_path))
        self.conf = conf

    def find(
        self, img: np.ndarray, class_id: YoloEnum, conf: float | None = None
    ) -> tuple[tuple[int, int], float] | None:
        """在图中检测指定 class_id,返回置信度最高框的中心点与分数,无匹配返回 None;`conf=None` 时用 `self.conf`。"""
        threshold = self.conf if conf is None else conf
        results = self.yolo(img, conf=threshold, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None
        mask = boxes.cls.int() == class_id
        if not mask.any():
            return None
        cls_conf = boxes.conf[mask]
        cls_xyxy = boxes.xyxy[mask]
        best_idx = int(cls_conf.argmax())
        x1, y1, x2, y2 = cls_xyxy[best_idx].tolist()
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        return (cx, cy), float(cls_conf[best_idx])

    def find_challenge(
        self, img: np.ndarray, conf: float | None = None, log_prefix: str = ""
    ) -> tuple[int, int] | None:
        """YOLO 检测 '挑战' 按钮,命中时打印日志并返回中心点;`conf=None` 时用 `self.conf`。"""
        result = self.find(img, YoloEnum.CHALLENGE, conf)
        if result:
            pos, conf = result
            print(f"{log_prefix}  [YOLO] '挑战' detected @ {pos} conf={conf:.2f}")
            return pos
        return None

    def find_auto(self, img: np.ndarray, conf: float | None = None) -> tuple[int, int] | None:
        """YOLO 检测 '自动' 按钮,只返回中心点(战斗中持续可见即代表未结算);`conf=None` 时用 `self.conf`。"""
        result = self.find(img, YoloEnum.AUTO, conf)
        if result:
            return result[0]
        return None
