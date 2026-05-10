import subprocess
import time

import cv2
import numpy as np
from loguru import logger

from settings import settings


class AdbClient:
    def __init__(self, device: str = settings.adb_device, retries: int = settings.adb_retries):
        """封装与单台 ADB 设备的所有交互(连接 / 截屏 / 点击);构造时即确认连接,失败操作最多重试 `retries` 次。"""
        self.device = device
        self.retries = retries
        self._ensure_connected()

    def _ensure_connected(self) -> None:
        """确认 ADB 设备在线;不在线则尝试 `adb connect`,超过 `self.retries` 次后抛错。"""
        for attempt in range(1, self.retries + 1):
            result = subprocess.run(
                ["adb", "devices"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            for line in result.stdout.splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == self.device and parts[1] == "device":
                    logger.info(f"[ADB] Connected to {self.device}.")
                    return
            logger.warning(f"[ADB] {self.device} not online (attempt {attempt}/{self.retries}), trying `adb connect`...")
            subprocess.run(
                ["adb", "connect", self.device],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            time.sleep(2)
        raise RuntimeError(
            f"Could not connect to ADB device {self.device}. " f"Make sure the emulator is running and reachable."
        )

    def screenshot(self, retries: int | None = None) -> np.ndarray:
        """通过 ADB `screencap` 截屏并解码为 BGR 图像,失败重试 `retries` 次后抛错;`retries=None` 时用 `self.retries`。"""
        attempts = self.retries if retries is None else retries
        png_magic = b"\x89PNG\r\n\x1a\n"
        for attempt in range(1, attempts + 1):
            result = subprocess.run(
                ["adb", "-s", self.device, "exec-out", "screencap", "-p"],
                capture_output=True,
            )
            data = result.stdout
            # Some devices (e.g. multi-display) prepend a `[Warning] ...` text line to stdout
            # before the PNG bytes. Slice to the PNG magic header so cv2 can decode.
            idx = data.find(png_magic)
            if idx > 0:
                data = data[idx:]
            if data:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
            logger.warning(f"[screenshot] Empty response (attempt {attempt}/{attempts}), retrying...")
            time.sleep(1)
        raise RuntimeError("Failed to capture screenshot after retries — check ADB connection.")

    def tap(self, x: int, y: int, label: str = "", jitter: int = 30):
        """在 (x, y) 加 ±jitter 像素随机抖动(jitter=0 关闭)后通过 ADB 点击屏幕。"""
        if jitter > 0:
            x += np.random.randint(-jitter, jitter + 1)
            y += np.random.randint(-jitter, jitter + 1)
        name = f"'{label}' " if label else ""
        logger.info(f"Tapping {name}@ ({x}, {y})")
        subprocess.run(["adb", "-s", self.device, "shell", "input", "tap", str(x), str(y)])
