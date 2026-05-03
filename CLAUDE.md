# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`Onmyoji-YOLO-OCR` automates repetitive dungeon runs in the Onmyoji (阴阳师) mobile game. It captures screenshots from an Android emulator over ADB, uses a multi-class YOLO model to locate UI buttons (挑战 / 自动) and EasyOCR to read settlement-screen Chinese text, then taps the screen via ADB to drive the battle loop.

## Commands

**Environment setup** (uv manages the venv):
```powershell
uv sync
```

**Run the automation:**
```powershell
uv run main.py                              # infinite loop
uv run main.py --runs 50 --battle-duration 7
```
- `--runs`: number of challenge loops (default `0` = infinite, exits when 挑战 attempts are exhausted)
- `--battle-duration`: seconds to wait after clicking 挑战 before polling for settlement (default `5`)

**Install/update dependencies:**
```powershell
uv add <package>
uv remove <package>
```

## Architecture

The entire codebase is `main.py`. There are no modules, packages, or tests.

**Core loop** (inside `main()`):
1. `step_click_challenge(last_pos)` — taps the cached 挑战 position first if available, otherwise runs YOLO to locate it. After tapping, re-screens to confirm the button is gone; gives up after 3 consecutive unsuccessful taps (treated as "attempts exhausted, exit cleanly").
2. Sleep `battle_duration` seconds.
3. `step_wait_for_settlement()` — runs in two phases, each bounded by `BATTLE_TIMEOUT`:
   - **Phase 1 (battle in progress)**: polls YOLO for the 自动 button. While 自动 is visible, the battle is still running. Once 自动 disappears, OCR-checks for 继续 or 本次通关时间 to confirm the settlement screen has appeared and exits the phase.
   - **Phase 2 (settlement)**: polls OCR for 点击屏幕继续 / 本次通关时间; taps 本次通关时间 to advance multi-page settlement screens; falls back to tapping the bottom-center of the screen (`w/2, h*0.98`) to dismiss intermediate prompts. If 挑战 reappears via YOLO, treats settlement as already dismissed.
   Returns one of:
   - `SettlementState.CONTINUE` — found 点击屏幕继续, with the OCR hit dict
   - `SettlementState.CHALLENGE` — 挑战 reappeared on its own (auto-dismiss happened)
   - `SettlementState.TIMEOUT` — `BATTLE_TIMEOUT` exceeded
4. `step_click_continue(found)` — taps the settlement screen, then waits for 挑战 to reappear via YOLO. Re-taps 继续 if it's still visible.

**Detection pipeline**:
- **YOLO** (`find_yolo`, plus `_find_challenge` / `_find_auto` helpers): `ultralytics.YOLO` lazy-loaded from `YOLO_MODEL_PATH` (`models/multi.pt`). The model is multi-class — class IDs are defined in the `YoloClass` IntEnum (`CHALLENGE = 0`, `AUTO = 1`). `find_yolo(img, class_id)` returns the highest-confidence box center for the requested class, or `None`.
- **OCR**: split into three layers:
  - `ocr_screen(img)` — lazy-loads `easyocr.Reader(["ch_sim", "en"], gpu=True)`, runs OCR, and bakes in two side effects: (a) if 正在连接 is detected it re-screens in a loop until reconnected; (b) if 拒绝 appears in the lower 60% center region it taps it and re-screens. Returns `(possibly_updated_img, results)`.
  - `filter_ocr(results, img_shape, target, conf, region)` — pure filter over an existing results list; supports an optional `region=(x0, y0, x1, y1)` tuple in fractional image coordinates.
  - `find_ocr(img, target, conf, region)` — convenience wrapper that calls `ocr_screen` then `filter_ocr`. Use this for one-shot lookups; use `ocr_screen` + multiple `filter_ocr` calls when you need several queries against the same screen.

**ADB interface**: all device I/O goes through `subprocess.run(["adb", "-s", ADB_DEVICE, ...])`. Default `ADB_DEVICE = "127.0.0.1:16384"` targets MuMu emulator. `main()` calls `ensure_adb_connected()` at startup, which scans `adb devices` for `ADB_DEVICE` in `device` state and runs `adb connect` up to 3× before raising. All `subprocess.run` calls that capture text use `encoding="utf-8", errors="replace"` to avoid Windows GBK decode errors on adb daemon output. Two ADB call patterns:
- `adb exec-out screencap -p` → raw PNG bytes on stdout, decoded with `cv2.imdecode`. The `screenshot()` helper retries 3× and only checks `result.stdout` (it does not surface stderr or returncode, so an offline device shows up as "Empty response").
- `adb shell input tap X Y` for taps. `tap()` adds ±30px jitter.

## Key Constants

| Constant | Default | Purpose |
|---|---|---|
| `ADB_DEVICE` | `127.0.0.1:16384` | Emulator ADB address |
| `POLL_INTERVAL` | 0.5s | Frequency of battle state checks |
| `BATTLE_TIMEOUT` | 300s | Max time to wait for a battle to end (applied per phase) |
| `CHALLENGE_TIMEOUT` | 120s | Max time to find/dismiss 挑战 |
| `CONF` | 0.3 | Minimum OCR confidence threshold |
| `YOLO_MODEL_PATH` | `models/multi.pt` | Multi-class YOLO weights (挑战 + 自动) |
| `YOLO_CONF` | 0.5 | Minimum YOLO detection confidence |

## Dependencies

Torch is pulled from the PyTorch CUDA 12.8 index (configured in `pyproject.toml` under `[tool.uv.sources]`). Both EasyOCR and Ultralytics initialize on the GPU; running `uv sync` without CUDA-capable GPU drivers will fail for the torch/torchvision packages.
