# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`yys-ocr` automates repetitive dungeon runs in the Onmyoji (阴阳师) mobile game. It uses ADB to capture screenshots from an Android emulator, EasyOCR to detect Chinese/English UI text, and taps the screen via ADB to advance through the battle loop.

## Commands

**Environment setup** (uv manages the venv):
```powershell
uv sync
```

**Run the automation:**
```powershell
uv run loop_activity.py --runs 300 --battle-duration 7
```
- `--runs`: number of challenge loops (default 300)
- `--battle-duration`: seconds to wait after clicking 挑战 before polling for settlement (default 7)

**Install/update dependencies:**
```powershell
uv add <package>
uv remove <package>
```

## Architecture

The entire codebase is `loop_activity.py`. There are no modules, packages, or tests.

**Core loop** (inside `main()`):
1. `step_click_challenge()` — finds and taps 挑战 (bottom-right region), dismisses any lingering settlement screens
2. Sleep `battle_duration` seconds
3. `step_wait_for_settlement()` — polls for 点击屏幕继续 (settlement) or 挑战 reappearing (meaning auto-dismiss happened); returns a `SettlementState`
4. `step_click_continue()` — taps the settlement screen and waits for 挑战 to reappear, with optional Claude AI fallback if stuck

**OCR pipeline** (`find_ocr()`):
- Lazy-loads `easyocr.Reader(["ch_sim", "en"], gpu=True)` on first call
- Detects `正在连接` (network reconnect) and retries in a loop until reconnected
- Accepts a `region` tuple `(x0, y0, x1, y1)` as fractions of image dimensions to constrain the search area
- Returns the highest-confidence match dict `{text, score, cx, cy}` or `None`

**ADB interface**: all device I/O goes through `subprocess.run(["adb", "-s", ADB_DEVICE, ...])`. The default device address `127.0.0.1:16384` targets MuMu emulator; change `ADB_DEVICE` at the top of the file for other emulators.

**Claude AI fallback** (`ask_ai_for_help()`): disabled by default (`ENABLE_AI_HELP = False`). When enabled, sends a base64-encoded PNG screenshot to `claude-opus-4-7` with a Chinese prompt asking what state the game is in, triggered after `CONTINUE_AI_TIMEOUT` seconds of being stuck on the settlement screen.

## Key Constants

| Constant | Default | Purpose |
|---|---|---|
| `ADB_DEVICE` | `127.0.0.1:16384` | Emulator ADB address |
| `POLL_INTERVAL` | 3s | Frequency of battle state checks |
| `BATTLE_TIMEOUT` | 300s | Max time to wait for a battle to end |
| `CHALLENGE_TIMEOUT` | 120s | Max time to find the 挑战 button |
| `CONTINUE_AI_TIMEOUT` | 120s | Seconds stuck before AI assist triggers |
| `ENABLE_AI_HELP` | `False` | Enable Claude AI screenshot analysis |
| `CONF` | 0.3 | Minimum OCR confidence threshold |

## Dependencies

Torch is pulled from the PyTorch CUDA 12.8 index (configured in `pyproject.toml` under `[tool.uv.sources]`). Running `uv sync` without GPU drivers will fail for the torch/torchvision packages.
