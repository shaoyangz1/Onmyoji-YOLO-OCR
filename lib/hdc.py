import os
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np
from loguru import logger

from settings import settings

# snapshot_display 只接受 .jpeg 后缀(.png 会被设备端拒绝:suffix must be .jpeg)。
_REMOTE_SCREEN = "/data/local/tmp/yys_hdc_screen.jpeg"


def _resolve_hdc_bin() -> str:
    """优先用仓库自带的 hwtools/hdc.exe(随项目分发,免装 HiSuite/DevEco);缺失则回退 PATH 上的 hdc。

    scoop 等通过 .cmd shim 暴露 hdc 时没有 .exe,subprocess(shell=False)走 CreateProcess 只认 .exe 会
    WinError 2;shutil.which 会应用 PATHEXT 解析出 .cmd 完整路径,解析不到再退回裸名让后续调用自然报错。
    """
    bundled = settings.root_dir.joinpath("hwtools", "hdc.exe" if os.name == "nt" else "hdc")
    if bundled.exists():
        return str(bundled)
    return shutil.which("hdc") or "hdc"


_HDC_BIN = _resolve_hdc_bin()


class HdcClient:
    def __init__(self, device: str = settings.hdc_device, retries: int = settings.adb_retries):
        """封装与单台 HDC(鸿蒙)设备的交互(连接 / 截屏 / 点击),接口与 `AdbClient` 一致;构造时即确认连接。"""
        self.device = device
        self.retries = retries
        self._local_screen = os.path.join(tempfile.gettempdir(), "yys_hdc_screen.jpeg")
        self._ensure_connected()

    def _run(self, args: list[str], capture_text: bool = True) -> subprocess.CompletedProcess:
        """统一拼接 `hdc -t <device> ...` 并执行;文本捕获时用 utf-8/replace 避开 Windows GBK 解码错误。"""
        cmd = [_HDC_BIN, "-t", self.device, *args]
        if capture_text:
            return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        return subprocess.run(cmd, capture_output=True)

    def _ensure_connected(self) -> None:
        """USB 直连:轮询 `hdc list targets` 直到序列号在线,超过 `self.retries` 次后抛错(HDC 无法主动 connect USB 设备)。"""
        for attempt in range(1, self.retries + 1):
            result = subprocess.run(
                [_HDC_BIN, "list", "targets"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            for line in result.stdout.splitlines():
                if line.strip() == self.device:
                    logger.info(f"[HDC] Connected to {self.device}.")
                    return
            logger.warning(f"[HDC] {self.device} not online (attempt {attempt}/{self.retries}), waiting...")
            time.sleep(2)
        raise RuntimeError(
            f"Could not find HDC device {self.device}. Make sure it is plugged in and `hdc list targets` lists it."
        )

    def screenshot(self, retries: int | None = None) -> np.ndarray:
        """`snapshot_display` 截到设备临时文件,再 `file recv` 拉回本地解码为 BGR;失败重试 `retries` 次后抛错。"""
        attempts = self.retries if retries is None else retries
        for attempt in range(1, attempts + 1):
            snap = self._run(["shell", "snapshot_display", "-f", _REMOTE_SCREEN])
            if os.path.exists(self._local_screen):
                os.remove(self._local_screen)
            self._run(["file", "recv", _REMOTE_SCREEN, self._local_screen])
            if os.path.exists(self._local_screen):
                img = cv2.imread(self._local_screen, cv2.IMREAD_COLOR)
                if img is not None:
                    return img
            detail = (snap.stdout or snap.stderr or "").strip()
            logger.warning(f"[screenshot] Empty response (attempt {attempt}/{attempts}): {detail!r}, retrying...")
            time.sleep(1)
        raise RuntimeError("Failed to capture screenshot after retries — check HDC connection.")

    def tap(self, x: int, y: int, label: str = "", jitter: int = 30):
        """在 (x, y) 加 ±jitter 像素随机抖动(jitter=0 关闭)后通过 HDC `uinput -T -c` 点击屏幕。"""
        if jitter > 0:
            x += np.random.randint(-jitter, jitter + 1)
            y += np.random.randint(-jitter, jitter + 1)
        name = f"'{label}' " if label else ""
        logger.info(f"Tapping {name}@ ({x}, {y})")
        self._run(["shell", "uinput", "-T", "-c", str(x), str(y)], capture_text=False)
