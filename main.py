import argparse
import time

import numpy as np

from lib.adb import AdbClient
from lib.models import SettlementState, YoloEnum
from lib.ocr import OcrReader
from lib.yolo import YoloDetector
from settings import settings


POLL_INTERVAL = 0.5  # 战斗状态轮询间隔(秒)
BATTLE_TIMEOUT = 300  # 单次战斗等待结算的最长时间(秒,按阶段独立计算)
CHALLENGE_TIMEOUT = 120  # 定位 / 关闭 '挑战' 按钮的最长时间(秒,按副本调整)


class OnmyojiBot:
    def __init__(self, adb_device: str | None = None):
        """连接 ADB 设备并预加载 YOLO / OCR 模型,任何一步失败都直接抛错。"""
        self.adb = AdbClient(adb_device) if adb_device else AdbClient()
        self.yolo = YoloDetector(settings.root_dir.joinpath("yolo/multi.pt"))
        self.ocr = OcrReader()
        self._last_status_len = 0

    def _status(self, msg: str) -> None:
        """\r 刷新单行状态,按上一条长度补空格清掉残影;遇到换行打印请调用 `_status_end`。"""
        pad = " " * max(0, self._last_status_len - len(msg))
        print(f"\r{msg}{pad}", end="", flush=True)
        self._last_status_len = len(msg)

    def _status_end(self) -> None:
        """状态行结束:若刚写过状态行则补一个换行,否则什么都不做。让随后的 print 不要在没状态行时多吐空行。"""
        if self._last_status_len > 0:
            print()
            self._last_status_len = 0

    def _screen(self, img: np.ndarray) -> tuple[np.ndarray, list]:
        """跑 OCR;游戏内 '正在连接' 等待重连,'拒绝' 弹窗自动点击关闭,返回 (最终图, 结果)。"""
        reconnecting = False
        while True:
            h, w = img.shape[:2]
            results = self.ocr.reader.readtext(img)
            if any("正在连接" in text for _, text, score in results if score >= self.ocr.conf):
                if not reconnecting:
                    self._status_end()
                    print("  [Network] '正在连接' detected, waiting for reconnection...")
                    reconnecting = True
                time.sleep(2)
                img = self.adb.screenshot()
                continue
            if reconnecting:
                print("  [Network] Reconnected, resuming.")
                reconnecting = False
            found_reject = False
            for box, text, score in results:
                if "拒绝" in text and score >= self.ocr.conf:
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    cx, cy = int(np.mean(xs)), int(np.mean(ys))
                    if not (w * 0.1 <= cx <= w * 0.9 and h * 0.4 <= cy <= h * 1.0):
                        continue
                    print(f"  [Dialog] '拒绝' detected, tapping @ ({cx}, {cy})")
                    self.adb.tap(cx, cy, label="拒绝")
                    time.sleep(1)
                    img = self.adb.screenshot()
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
        print("  Looking for '挑战'...")
        deadline = time.time() + CHALLENGE_TIMEOUT
        tapped = False
        consecutive_taps = 0

        if last_pos is not None:
            cx, cy = last_pos
            print(f"  Trying cached '挑战' @ ({cx}, {cy})")
            self.adb.tap(cx, cy, label="挑战")
            tapped = True
            consecutive_taps += 1
            time.sleep(2)
            confirm = self.adb.screenshot()
            if not self.yolo.find_challenge(confirm):
                print("  '挑战' dismissed via cache, battle started.")
                return last_pos

        last_tapped: tuple[int, int] | None = last_pos
        while time.time() < deadline:
            img = self.adb.screenshot()

            pos = self.yolo.find_challenge(img)
            if pos:
                cx, cy = pos
                self.adb.tap(cx, cy, label="挑战")
                tapped = True
                consecutive_taps += 1
                last_tapped = (cx, cy)
                time.sleep(2)
                confirm = self.adb.screenshot()
                if not self.yolo.find_challenge(confirm):
                    print("  '挑战' dismissed, battle started.")
                    return last_tapped
                if consecutive_taps >= 3:
                    print("  '挑战' still visible after 3 taps, attempts likely exhausted.")
                    return None
                print("  '挑战' still visible, retrying tap...")
                continue

            settlement = self._find(img, "继续", region=(0.0, 0.6, 1.0, 1.0))
            if settlement:
                print(f"  Found '点击屏幕继续' @ ({settlement['cx']}, {settlement['cy']}), tapping to clear...")
                self.adb.tap(settlement["cx"], settlement["cy"], label="继续")
                time.sleep(2)
                tapped = False
                deadline = time.time() + CHALLENGE_TIMEOUT
                continue

            if tapped:
                print("  Neither found after tapping '挑战', battle in progress.")
                return last_tapped

            elapsed = int(time.time() - (deadline - CHALLENGE_TIMEOUT))
            print(f"  Neither found ({elapsed}s / {CHALLENGE_TIMEOUT}s)...")
            time.sleep(1)

        print(f"  ERROR: Could not find '挑战' within {CHALLENGE_TIMEOUT}s.")
        return None

    def step_wait_for_settlement(self) -> tuple[SettlementState, dict | None]:
        """步骤 2:先等 '自动' 消失(战斗结束),再轮询结算屏幕,返回 (状态, OCR 命中)。"""
        deadline = time.time() + BATTLE_TIMEOUT

        print("  [YOLO] Battle in progress, waiting for '自动' to disappear...")
        while time.time() < deadline:
            img = self.adb.screenshot()
            if not self.yolo.find_auto(img):
                img, results = self._screen(img)
                shape = img.shape[:2]
                found = self.ocr.filter(results, shape, "继续", region=(0.0, 0.6, 1.0, 1.0))
                if found:
                    self._status_end()
                    print(f"  Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})")
                    return SettlementState.CONTINUE, found
                if self.ocr.filter(results, shape, "本次通关时间", region=(0.1, 0.4, 0.9, 1.0)):
                    self._status_end()
                    print(f"  '本次通关时间' detected, exiting battle phase.")
                    break
                elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
                self._status(f"  '自动' missed but no settlement signs, treating as battle in progress... ({elapsed}s)")
                time.sleep(POLL_INTERVAL)
                continue
            elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
            self._status(f"  '自动' visible, battle in progress... ({elapsed}s elapsed)")
            time.sleep(POLL_INTERVAL)
        else:
            self._status_end()
            print(f"  WARNING: '自动' still visible after {BATTLE_TIMEOUT}s, falling through to settlement check.")

        deadline = time.time() + BATTLE_TIMEOUT
        self._status_end()
        print("  [OCR] Battle ended, waiting for settlement '点击屏幕继续'...")
        while time.time() < deadline:
            img = self.adb.screenshot()
            img, results = self._screen(img)
            h, w = img.shape[:2]

            found = self.ocr.filter(results, (h, w), "继续", region=(0.0, 0.6, 1.0, 1.0))
            if found:
                self._status_end()
                print(f"  Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})")
                return SettlementState.CONTINUE, found
            cleartime = self.ocr.filter(results, (h, w), "本次通关时间", region=(0.1, 0.4, 0.9, 1.0))
            if cleartime:
                self._status_end()
                print(f"  Found '本次通关时间' @ ({cleartime['cx']}, {cleartime['cy']}), re-checking for '点击屏幕继续' first...")
                found = None
                for attempt in range(1, 4):
                    found = self._find(self.adb.screenshot(), "继续", region=(0.0, 0.6, 1.0, 1.0))
                    if found:
                        break
                    print(f"  '点击屏幕继续' not found (attempt {attempt}/3), retrying...")
                    time.sleep(POLL_INTERVAL)
                if found:
                    print(f"  Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})")
                    return SettlementState.CONTINUE, found
                print(f"  No '点击屏幕继续' after 3 attempts, tapping '本次通关时间' to advance...")
                self.adb.tap(cleartime["cx"], cleartime["cy"], label="本次通关时间")
                time.sleep(1)
                self._status_end()
                continue
            challenge = self.yolo.find(img, YoloEnum.CHALLENGE)
            if challenge:
                pos, conf = challenge
                self._status_end()
                print(f"  [YOLO] '挑战' detected @ {pos} conf={conf:.2f}")
                print(f"  '挑战' appeared directly, settlement already dismissed.")
                return SettlementState.CHALLENGE, None
            # TODO: replace center tap with YOLO-based "自动" button detection
            cx, cy = w // 2, int(h * 0.98)
            elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
            self._status(f"  Settlement loading... ({elapsed}s) tapping ({cx}, {cy})")
            self.adb.tap(cx, cy, jitter=0)
            time.sleep(POLL_INTERVAL)
        self._status_end()
        print(f"  ERROR: Settlement timed out after {BATTLE_TIMEOUT}s.")
        return SettlementState.TIMEOUT, None

    def step_click_continue(self, found: dict) -> bool:
        """步骤 3:点击 '点击屏幕继续' 并等待 '挑战' 重新出现;若仍可见则重点。"""
        self.adb.tap(found["cx"], found["cy"], label="继续")
        print("  Waiting for '挑战' to reappear...")
        deadline = time.time() + CHALLENGE_TIMEOUT
        while time.time() < deadline:
            img = self.adb.screenshot()

            challenge_pos = self.yolo.find_challenge(img)
            if challenge_pos:
                print(f"  '挑战' confirmed @ {challenge_pos}, page ready.")
                return True
            still_there = self._find(img, "继续", region=(0.0, 0.6, 1.0, 1.0))
            if still_there:
                print(f"  '点击屏幕继续' still visible, tapping again...")
                self.adb.tap(still_there["cx"], still_there["cy"], label="继续")
                deadline = time.time() + CHALLENGE_TIMEOUT
            time.sleep(1)
        print(f"  WARNING: '挑战' did not reappear within {CHALLENGE_TIMEOUT}s of last tap.")
        return False

    def run(self, runs: int = 0, battle_duration: int = 3) -> None:
        """主循环:重复执行 挑战 → 等结算 → 继续 三步,直到次数耗尽或任一步失败。"""
        run = 0
        last_challenge_pos: tuple[int, int] | None = None
        while True:
            run += 1
            print(f"{'='*40}")
            print(f"Run {run}" + (f"/{runs}" if runs else ""))
            print(f"{'='*40}")

            run_start = time.time()

            print("\nStep 1: Click '挑战'")
            last_challenge_pos = self.step_click_challenge(last_challenge_pos)
            if last_challenge_pos is None:
                print("Aborting.")
                return
            print(f"  Waiting {battle_duration}s for battle to end...")
            time.sleep(battle_duration)

            print("\nStep 2: Wait for victory / settlement")
            state, settlement = self.step_wait_for_settlement()
            if state == SettlementState.TIMEOUT:
                print("Aborting.")
                return
            elif state == SettlementState.CHALLENGE:
                print("  Skipping Step 3 (settlement already cleared).")
            else:
                print("\nStep 3: Click '点击屏幕继续'")
                if not self.step_click_continue(settlement):
                    print("Aborting.")
                    return

            elapsed = time.time() - run_start
            remaining = f"{runs - run}" if runs else "ENDLESS"
            print(f"\nRun {run} complete. Time: {elapsed:.1f}s | Remaining: {remaining}")

            if runs and run >= runs:
                print(f"\nAll {runs} runs completed successfully.")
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
    print(f"Starting {runs_label} challenge run(s), battle duration: {args.battle_duration}s.\n")

    bot = OnmyojiBot()
    bot.run(runs=args.runs, battle_duration=args.battle_duration)


if __name__ == "__main__":
    main()
