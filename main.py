import argparse
import time

import numpy as np
from loguru import logger

from lib.adb import AdbClient
from lib.hdc import HdcClient
from lib.models import SettlementState
from lib.ocr import OcrReader
from lib.yolo import YoloDetector
from settings import settings  # noqa: F401  # configure loguru

POLL_INTERVAL = 0.5  # 战斗中(确认 '自动' 可见)的轮询间隔(秒)
SETTLEMENT_POLL_INTERVAL = 0.1  # '自动' 消失后等待结算屏出现的轮询间隔(秒,OCR 本身已耗时)
BATTLE_TIMEOUT = 300  # 单次战斗等待结算的最长时间(秒,按阶段独立计算)
CHALLENGE_TIMEOUT = 120  # 定位 / 关闭 '挑战' 按钮的最长时间(秒,按副本调整)


class OnmyojiBot:
    def __init__(self, adb_device: str | None = None):
        """连接设备(`hdc_device` 非空走 HDC,否则 ADB)并预加载 YOLO / OCR 模型,任何一步失败都直接抛错。"""
        if settings.hdc_device:
            self.device: AdbClient | HdcClient = HdcClient(settings.hdc_device)
        else:
            self.device = AdbClient(adb_device) if adb_device else AdbClient()
        self.yolo = YoloDetector(settings.root_dir.joinpath("yolo/multi.pt"))
        self.ocr = OcrReader()

    def _screen(self, img: np.ndarray) -> tuple[np.ndarray, list]:
        """跑 OCR;游戏内 '正在连接' 等待重连,'拒绝' 弹窗自动点击关闭,返回 (最终图, 结果)。"""
        reconnecting = False
        while True:
            h, w = img.shape[:2]
            results = self.ocr.reader.readtext(img)
            if any("正在连接" in text for _, text, score in results if score >= self.ocr.conf):
                if not reconnecting:
                    logger.info("[Network] '正在连接' detected, waiting for reconnection...")
                    reconnecting = True
                time.sleep(2)
                img = self.device.screenshot()
                continue
            if reconnecting:
                logger.info("[Network] Reconnected, resuming.")
                reconnecting = False
            found_reject = False
            for box, text, score in results:
                if "拒绝" in text and score >= self.ocr.conf:
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    cx, cy = int(np.mean(xs)), int(np.mean(ys))
                    if not (w * 0.1 <= cx <= w * 0.9 and h * 0.4 <= cy <= h * 1.0):
                        continue
                    logger.info(f"[Dialog] '拒绝' detected, tapping @ ({cx}, {cy})")
                    self.device.tap(cx, cy, label="拒绝")
                    time.sleep(1)
                    img = self.device.screenshot()
                    found_reject = True
                    break
            if found_reject:
                continue
            return img, results

    def _find(
        self,
        img: np.ndarray,
        target: str,
        conf: float | None = None,
        region: tuple[float, float, float, float] | None = None,
    ) -> dict | None:
        """带弹窗处理的单目标 OCR 查询(`_screen` + `OcrReader.filter` 的便捷包装);`conf=None` 时用 `OcrReader.conf`。"""
        img, results = self._screen(img)
        return self.ocr.filter(results, img.shape[:2], target, conf, region)

    def step_click_challenge(self, last_pos: tuple[int, int] | None = None) -> tuple[int, int] | None:
        """步骤 1:优先点缓存位置,否则 YOLO 定位 '挑战' 并点击,直到按钮消失;连续 3 次失败视为次数耗尽。"""
        logger.info("Looking for '挑战'...")
        deadline = time.time() + CHALLENGE_TIMEOUT
        tapped = False
        consecutive_taps = 0

        if last_pos is not None:
            cx, cy = last_pos
            logger.info(f"Trying cached '挑战' @ ({cx}, {cy})")
            self.device.tap(cx, cy, label="挑战")
            tapped = True
            consecutive_taps += 1
            time.sleep(2)
            confirm = self.device.screenshot()
            if not self.yolo.find_challenge(confirm):
                logger.info("'挑战' dismissed via cache, battle started.")
                return last_pos

        last_tapped: tuple[int, int] | None = last_pos
        while time.time() < deadline:
            img = self.device.screenshot()

            pos = self.yolo.find_challenge(img)
            if pos:
                cx, cy = pos
                self.device.tap(cx, cy, label="挑战")
                tapped = True
                consecutive_taps += 1
                last_tapped = (cx, cy)
                time.sleep(2)
                confirm = self.device.screenshot()
                if not self.yolo.find_challenge(confirm):
                    logger.info("'挑战' dismissed, battle started.")
                    return last_tapped
                if consecutive_taps >= 3:
                    logger.warning("'挑战' still visible after 3 taps, attempts likely exhausted.")
                    return None
                logger.info("'挑战' still visible, retrying tap...")
                continue

            settlement = self._find(img, "继续", region=(0.0, 0.6, 1.0, 1.0))
            if settlement:
                logger.info(f"Found '点击屏幕继续' @ ({settlement['cx']}, {settlement['cy']}), tapping to clear...")
                self.device.tap(settlement["cx"], settlement["cy"], label="点击屏幕继续")
                time.sleep(2)
                tapped = False
                deadline = time.time() + CHALLENGE_TIMEOUT
                continue

            if tapped:
                logger.info("Neither found after tapping '挑战', battle in progress.")
                return last_tapped

            elapsed = int(time.time() - (deadline - CHALLENGE_TIMEOUT))
            logger.info(f"Neither found ({elapsed}s / {CHALLENGE_TIMEOUT}s)...")
            time.sleep(1)

        logger.error(f"Could not find '挑战' within {CHALLENGE_TIMEOUT}s.")
        return None

    def step_wait_for_settlement(self) -> tuple[SettlementState, dict | None]:
        """步骤 2:先等 '自动' 消失(战斗结束),再轮询结算屏幕,返回 (状态, OCR 命中)。"""
        deadline = time.time() + BATTLE_TIMEOUT

        logger.info("[YOLO] Battle in progress, waiting for '自动' to disappear...")
        while time.time() < deadline:
            img = self.device.screenshot()
            if not self.yolo.find_auto(img):
                img, results = self._screen(img)
                shape = img.shape[:2]
                found = self.ocr.filter(results, shape, "继续", region=(0.0, 0.6, 1.0, 1.0))
                if found:
                    logger.info(
                        f"Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})"
                    )
                    return SettlementState.CONTINUE, found
                cleartime = self.ocr.filter(results, shape, "本次通关时间", region=(0.1, 0.4, 0.9, 1.0))
                if cleartime:
                    logger.info(
                        f"'本次通关时间' detected @ ({cleartime['cx']}, {cleartime['cy']}), tapping to advance..."
                    )
                    self.device.tap(cleartime["cx"], cleartime["cy"], label="本次通关时间")
                    time.sleep(1)
                    break
                elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
                logger.info(f"'自动' missed but no settlement signs, treating as battle in progress... ({elapsed}s)")
                time.sleep(SETTLEMENT_POLL_INTERVAL)
                continue
            elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
            logger.info(f"'自动' visible, battle in progress... ({elapsed}s elapsed)")
            time.sleep(POLL_INTERVAL)
        else:
            logger.warning(f"'自动' still visible after {BATTLE_TIMEOUT}s, falling through to settlement check.")

        deadline = time.time() + BATTLE_TIMEOUT
        logger.info("[OCR] Battle ended, polling for settlement...")
        while time.time() < deadline:
            img = self.device.screenshot()
            img, results = self._screen(img)
            shape = img.shape[:2]

            found = self.ocr.filter(results, shape, "继续", region=(0.0, 0.6, 1.0, 1.0))
            if found:
                logger.info(f"Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})")
                return SettlementState.CONTINUE, found
            cleartime = self.ocr.filter(results, shape, "本次通关时间", region=(0.1, 0.4, 0.9, 1.0))
            if cleartime:
                logger.info(f"Found '本次通关时间' @ ({cleartime['cx']}, {cleartime['cy']}), tapping to advance...")
                self.device.tap(cleartime["cx"], cleartime["cy"], label="本次通关时间")
                time.sleep(1)
                found = self._find(self.device.screenshot(), "继续", region=(0.0, 0.6, 1.0, 1.0))
                if found:
                    logger.info(
                        f"Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})"
                    )
                    return SettlementState.CONTINUE, found
                continue
            if self.yolo.find_challenge(img):
                logger.info("'挑战' appeared directly, settlement already dismissed.")
                return SettlementState.CHALLENGE, None
            elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
            logger.info(f"Settlement loading... ({elapsed}s)")
            time.sleep(SETTLEMENT_POLL_INTERVAL)
        logger.error(f"Settlement timed out after {BATTLE_TIMEOUT}s.")
        return SettlementState.TIMEOUT, None

    def step_click_continue(self, found: dict) -> bool:
        """步骤 3:点击 '点击屏幕继续' 并等待 '挑战' 重新出现;若仍可见则重点。"""
        self.device.tap(found["cx"], found["cy"], label="继续")
        time.sleep(2)
        logger.info("Waiting for '挑战' to reappear...")
        deadline = time.time() + CHALLENGE_TIMEOUT
        while time.time() < deadline:
            img = self.device.screenshot()

            challenge_pos = self.yolo.find_challenge(img)
            if challenge_pos:
                logger.info(f"'挑战' confirmed @ {challenge_pos}, page ready.")
                return True
            still_there = self._find(img, "继续", region=(0.0, 0.6, 1.0, 1.0))
            if still_there:
                logger.info("'点击屏幕继续' still visible, tapping again...")
                self.device.tap(still_there["cx"], still_there["cy"], label="继续")
                deadline = time.time() + CHALLENGE_TIMEOUT
            time.sleep(1)
        logger.warning(f"'挑战' did not reappear within {CHALLENGE_TIMEOUT}s of last tap.")
        return False

    def run(self, runs: int = 0, battle_duration: int = 3) -> None:
        """主循环:重复执行 挑战 → 等结算 → 继续 三步,直到次数耗尽或任一步失败。"""
        run = 0
        last_challenge_pos: tuple[int, int] | None = None
        while True:
            run += 1
            logger.info("=" * 40)
            logger.info(f"Run {run}" + (f"/{runs}" if runs else ""))
            logger.info("=" * 40)

            run_start = time.time()

            logger.info("Step 1: Click '挑战'")
            last_challenge_pos = self.step_click_challenge(last_challenge_pos)
            if last_challenge_pos is None:
                logger.error("Aborting.")
                return
            logger.info(f"Waiting {battle_duration}s for battle to end...")
            time.sleep(battle_duration)

            logger.info("Step 2: Wait for victory / settlement")
            state, settlement = self.step_wait_for_settlement()
            if state == SettlementState.TIMEOUT:
                logger.error("Aborting.")
                return
            elif state == SettlementState.CHALLENGE:
                logger.info("Skipping Step 3 (settlement already cleared).")
            else:
                logger.info("Step 3: Click '点击屏幕继续'")
                if not self.step_click_continue(settlement):
                    logger.error("Aborting.")
                    return

            elapsed = time.time() - run_start
            remaining = f"{runs - run}" if runs else "ENDLESS"
            logger.info(f"Run {run} complete. Time: {elapsed:.1f}s | Remaining: {remaining}")

            if runs and run >= runs:
                logger.info(f"All {runs} runs completed successfully.")
                return


def main():
    """CLI 入口:解析参数,创建 OnmyojiBot 并启动 run 循环。"""
    parser = argparse.ArgumentParser(description="活动副本挑战自动化循环")
    parser.add_argument("--runs", type=int, default=0, help="挑战循环次数,0 = 无限循环(默认 0)")
    parser.add_argument(
        "--battle-duration",
        type=int,
        default=3,
        help="点击 '挑战' 后等待战斗结束的时间(秒,默认 3)",
    )
    args = parser.parse_args()

    runs_label = "ENDLESS" if args.runs == 0 else str(args.runs)
    logger.info(f"Starting {runs_label} challenge run(s), battle duration: {args.battle_duration}s.")

    bot = OnmyojiBot()
    bot.run(runs=args.runs, battle_duration=args.battle_duration)


if __name__ == "__main__":
    main()
