import argparse
import subprocess
import time
from enum import IntEnum, StrEnum
import cv2
import numpy as np
import easyocr
from ultralytics import YOLO


class SettlementState(StrEnum):
    CONTINUE = "continue"  # '继续' found, needs tapping
    CHALLENGE = "challenge"  # '挑战' appeared directly, settlement already dismissed
    TIMEOUT = "timeout"  # battle timed out


class YoloClass(IntEnum):
    CHALLENGE = 0
    AUTO = 1


ADB_DEVICE = "127.0.0.1:16384"
POLL_INTERVAL = 0.5  # seconds between battle state checks
BATTLE_TIMEOUT = 300  # seconds before giving up on a battle
CHALLENGE_TIMEOUT = 120  # seconds to find 挑战 before aborting (adjust per dungeon)
CONF = 0.3
YOLO_MODEL_PATH = "models/multi.pt"
YOLO_CONF = 0.5

_reader = None
_yolo = None


def get_reader():
    global _reader
    if _reader is None:
        print("Loading OCR model...")
        _reader = easyocr.Reader(["ch_sim", "en"], gpu=True)
    return _reader


def get_yolo():
    global _yolo
    if _yolo is None:
        print("Loading YOLO model...")
        _yolo = YOLO(YOLO_MODEL_PATH)
    return _yolo


def find_yolo(img: np.ndarray, class_id: YoloClass) -> tuple[tuple[int, int], float] | None:
    model = get_yolo()
    results = model(img, conf=YOLO_CONF, verbose=False)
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


def ensure_adb_connected(retries: int = 3, delay: float = 2.0) -> None:
    """Verify ADB_DEVICE is online; try `adb connect` if not. Raises on failure."""
    for attempt in range(1, retries + 1):
        result = subprocess.run(
            ["adb", "devices"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in result.stdout.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[0] == ADB_DEVICE and parts[1] == "device":
                print(f"  [ADB] Connected to {ADB_DEVICE}.")
                return
        print(f"  [ADB] {ADB_DEVICE} not online (attempt {attempt}/{retries}), trying `adb connect`...")
        subprocess.run(
            ["adb", "connect", ADB_DEVICE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        time.sleep(delay)
    raise RuntimeError(
        f"Could not connect to ADB device {ADB_DEVICE}. "
        f"Make sure the emulator is running and reachable."
    )


def screenshot(retries: int = 3) -> np.ndarray:
    for attempt in range(1, retries + 1):
        result = subprocess.run(
            ["adb", "-s", ADB_DEVICE, "exec-out", "screencap", "-p"],
            capture_output=True,
        )
        if result.stdout:
            img = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return img
        print(f"  [screenshot] Empty response (attempt {attempt}/{retries}), retrying...")
        time.sleep(1)
    raise RuntimeError("Failed to capture screenshot after retries — check ADB connection.")


def tap(x: int, y: int, label: str = "", jitter: int = 30):
    x += np.random.randint(-jitter, jitter + 1)
    y += np.random.randint(-jitter, jitter + 1)
    name = f"'{label}' " if label else ""
    print(f"  Tapping {name}@ ({x}, {y})")
    subprocess.run(["adb", "-s", ADB_DEVICE, "shell", "input", "tap", str(x), str(y)])


def ocr_screen(img: np.ndarray) -> tuple[np.ndarray, list]:
    """Run OCR with built-in '正在连接' / '拒绝' handling. Returns (final_img, results)."""
    reader = get_reader()
    reconnecting = False
    while True:
        h, w = img.shape[:2]
        results = reader.readtext(img)
        if any("正在连接" in text for _, text, score in results if score >= CONF):
            if not reconnecting:
                print("\n  [Network] '正在连接' detected, waiting for reconnection...")
                reconnecting = True
            time.sleep(2)
            img = screenshot()
            continue
        if reconnecting:
            print("  [Network] Reconnected, resuming.")
            reconnecting = False
        found_reject = False
        for box, text, score in results:
            if "拒绝" in text and score >= CONF:
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                cx, cy = int(np.mean(xs)), int(np.mean(ys))
                if not (w * 0.1 <= cx <= w * 0.9 and h * 0.4 <= cy <= h * 1.0):
                    continue
                print(f"  [Dialog] '拒绝' detected, tapping @ ({cx}, {cy})")
                tap(cx, cy, label="拒绝")
                time.sleep(1)
                img = screenshot()
                found_reject = True
                break
        if found_reject:
            continue
        return img, results


def filter_ocr(
    results: list,
    img_shape: tuple[int, int],
    target: str,
    conf: float = CONF,
    region: tuple[float, float, float, float] | None = None,
) -> dict | None:
    h, w = img_shape
    best = None
    for box, text, score in results:
        if target not in text or score < conf:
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


def find_ocr(
    img: np.ndarray,
    target: str,
    conf: float = CONF,
    region: tuple[float, float, float, float] | None = None,
) -> dict | None:
    img, results = ocr_screen(img)
    return filter_ocr(results, img.shape[:2], target, conf, region)


def _find_challenge(img: np.ndarray, log_prefix: str = "") -> tuple[int, int] | None:
    result = find_yolo(img, YoloClass.CHALLENGE)
    if result:
        pos, conf = result
        print(f"{log_prefix}  [YOLO] '挑战' detected @ {pos} conf={conf:.2f}")
        return pos
    return None


def _find_auto(img: np.ndarray) -> tuple[int, int] | None:
    result = find_yolo(img, YoloClass.AUTO)
    if result:
        return result[0]
    return None


def step_click_challenge(last_pos: tuple[int, int] | None = None) -> tuple[int, int] | None:
    print("  Looking for '挑战'...")
    deadline = time.time() + CHALLENGE_TIMEOUT
    tapped = False
    consecutive_taps = 0

    if last_pos is not None:
        cx, cy = last_pos
        print(f"  Trying cached '挑战' @ ({cx}, {cy})")
        tap(cx, cy, label="挑战")
        tapped = True
        consecutive_taps += 1
        time.sleep(2)
        confirm = screenshot()
        if not _find_challenge(confirm):
            print("  '挑战' dismissed via cache, battle started.")
            return last_pos

    last_tapped: tuple[int, int] | None = last_pos
    while time.time() < deadline:
        img = screenshot()

        pos = _find_challenge(img)
        if pos:
            cx, cy = pos
            tap(cx, cy, label="挑战")
            tapped = True
            consecutive_taps += 1
            last_tapped = (cx, cy)
            time.sleep(2)
            confirm = screenshot()
            if not _find_challenge(confirm):
                print("  '挑战' dismissed, battle started.")
                return last_tapped
            if consecutive_taps >= 3:
                print("  '挑战' still visible after 3 taps, attempts likely exhausted.")
                return None
            print("  '挑战' still visible, retrying tap...")
            continue

        settlement = find_ocr(img, "继续", region=(0.2, 0.6, 0.8, 1.0))
        if settlement:
            print(f"  Found '点击屏幕继续' @ ({settlement['cx']}, {settlement['cy']}), tapping to clear...")
            tap(settlement["cx"], settlement["cy"], label="继续")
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


def step_wait_for_settlement() -> tuple[SettlementState, dict | None]:
    deadline = time.time() + BATTLE_TIMEOUT

    print("  [YOLO] Battle in progress, waiting for '自动' to disappear...")
    while time.time() < deadline:
        img = screenshot()
        if not _find_auto(img):
            img, results = ocr_screen(img)
            shape = img.shape[:2]
            found = filter_ocr(results, shape, "继续", region=(0.2, 0.6, 0.8, 1.0))
            if found:
                print(f"\n  Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})")
                return SettlementState.CONTINUE, found
            if filter_ocr(results, shape, "本次通关时间", region=(0.1, 0.4, 0.9, 1.0)):
                print(f"\n  '本次通关时间' detected, exiting battle phase.")
                break
            elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
            print(f"\r  '自动' missed but no settlement signs, treating as battle in progress... ({elapsed}s)".ljust(70), end="", flush=True)
            time.sleep(POLL_INTERVAL)
            continue
        elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
        print(f"\r  '自动' visible, battle in progress... ({elapsed}s elapsed)".ljust(70), end="", flush=True)
        time.sleep(POLL_INTERVAL)
    else:
        print(f"\n  WARNING: '自动' still visible after {BATTLE_TIMEOUT}s, falling through to settlement check.")

    deadline = time.time() + BATTLE_TIMEOUT
    print("\n  [OCR] Battle ended, waiting for settlement '点击屏幕继续'...")
    while time.time() < deadline:
        img = screenshot()
        img, results = ocr_screen(img)
        h, w = img.shape[:2]

        found = filter_ocr(results, (h, w), "继续", region=(0.2, 0.6, 0.8, 1.0))
        if found:
            print(f"\n  Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})")
            return SettlementState.CONTINUE, found
        cleartime = filter_ocr(results, (h, w), "本次通关时间", region=(0.1, 0.4, 0.9, 1.0))
        if cleartime:
            print(f"\n  Found '本次通关时间' @ ({cleartime['cx']}, {cleartime['cy']}), re-checking for '点击屏幕继续' first...")
            found = find_ocr(screenshot(), "继续", region=(0.2, 0.6, 0.8, 1.0))
            if found:
                print(f"  Found '{found['text']}' (score={found['score']:.2f}) @ ({found['cx']}, {found['cy']})")
                return SettlementState.CONTINUE, found
            print(f"  No '点击屏幕继续', tapping '本次通关时间' to advance...")
            tap(cleartime["cx"], cleartime["cy"], label="本次通关时间")
            time.sleep(1)
            continue
        if _find_challenge(img, log_prefix="\n"):
            print(f"  '挑战' appeared directly, settlement already dismissed.")
            return SettlementState.CHALLENGE, None
        # TODO: replace center tap with YOLO-based "自动" button detection
        cx, cy = w // 2, int(h * 0.98)
        elapsed = int(time.time() - (deadline - BATTLE_TIMEOUT))
        print(f"\r  Settlement loading... ({elapsed}s) tapping ({cx}, {cy})".ljust(70), end="", flush=True)
        subprocess.run(["adb", "-s", ADB_DEVICE, "shell", "input", "tap", str(cx), str(cy)])
        time.sleep(POLL_INTERVAL)
    print(f"\n  ERROR: Settlement timed out after {BATTLE_TIMEOUT}s.")
    return SettlementState.TIMEOUT, None


def step_click_continue(found: dict) -> bool:
    tap(found["cx"], found["cy"], label="继续")
    print("  Waiting for '挑战' to reappear...")
    deadline = time.time() + CHALLENGE_TIMEOUT
    while time.time() < deadline:
        img = screenshot()

        challenge_pos = _find_challenge(img)
        if challenge_pos:
            print(f"  '挑战' confirmed @ {challenge_pos}, page ready.")
            return True
        still_there = find_ocr(img, "继续", region=(0.2, 0.6, 0.8, 1.0))
        if still_there:
            print(f"  '点击屏幕继续' still visible, tapping again...")
            tap(still_there["cx"], still_there["cy"], label="继续")
            deadline = time.time() + CHALLENGE_TIMEOUT
        time.sleep(1)
    print(f"  WARNING: '挑战' did not reappear within {CHALLENGE_TIMEOUT}s of last tap.")
    return False


def main():
    parser = argparse.ArgumentParser(description="Loop activity challenge automation")
    parser.add_argument("--runs", type=int, default=0, help="Number of challenge runs, 0 = infinite (default: 0)")
    parser.add_argument(
        "--battle-duration",
        type=int,
        default=5,
        help="Seconds to wait after clicking 挑战 before polling for settlement (default: 5)",
    )
    args = parser.parse_args()

    runs_label = "ENDLESS" if args.runs == 0 else str(args.runs)
    print(f"Starting {runs_label} challenge run(s), battle duration: {args.battle_duration}s.\n")

    print("Checking ADB connection...")
    ensure_adb_connected()

    run = 0
    last_challenge_pos: tuple[int, int] | None = None
    while True:
        run += 1
        print(f"{'='*40}")
        print(f"Run {run}" + (f"/{args.runs}" if args.runs else ""))
        print(f"{'='*40}")

        run_start = time.time()

        print("\nStep 1: Click '挑战'")
        last_challenge_pos = step_click_challenge(last_challenge_pos)
        if last_challenge_pos is None:
            print("Aborting.")
            return
        print(f"  Waiting {args.battle_duration}s for battle to end...")
        time.sleep(args.battle_duration)

        print("\nStep 2: Wait for victory / settlement")
        state, settlement = step_wait_for_settlement()
        if state == SettlementState.TIMEOUT:
            print("Aborting.")
            return
        elif state == SettlementState.CHALLENGE:
            print("  Skipping Step 3 (settlement already cleared).")
        else:
            print("\nStep 3: Click '点击屏幕继续'")
            if not step_click_continue(settlement):
                print("Aborting.")
                return

        elapsed = time.time() - run_start
        remaining = f"{args.runs - run}" if args.runs else "ENDLESS"
        print(f"\nRun {run} complete. Time: {elapsed:.1f}s | Remaining: {remaining}")

        if args.runs and run >= args.runs:
            print(f"\nAll {args.runs} runs completed successfully.")
            return


if __name__ == "__main__":
    main()
