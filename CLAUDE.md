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
- `--battle-duration`: seconds to wait after clicking 挑战 before polling for settlement (default `3`)

**Install/update dependencies:**
```powershell
uv add <package>
uv remove <package>
```

**Format / lint** (dev group, isort must run before black so its reordered imports get re-wrapped):
```powershell
uv run isort .
uv run black .
```

## Architecture

```
main.py              # OnmyojiBot class + CLI entry point (the orchestration layer)
settings.py          # pydantic-settings Settings (env-overridable, prefix YYS_)
lib/
  adb.py             # AdbClient — connect / screenshot / tap
  hdc.py             # HdcClient — HarmonyOS equivalent of AdbClient (same interface)
  yolo.py            # YoloDetector — multi-class button detection
  ocr.py             # OcrReader — EasyOCR wrapper + result filter
  models.py          # SettlementState (StrEnum), YoloEnum (IntEnum)
yolo/
  multi.pt           # multi-class YOLO weights (挑战 + 自动)
```

`OnmyojiBot.__init__` instantiates a device client (`HdcClient` if `settings.hdc_device` is non-empty, otherwise `AdbClient`), `YoloDetector`, `OcrReader` once at startup — any failure (offline emulator, missing weights, GPU unavailable) raises immediately. The device client is stored as `self.device` and the two clients are interchangeable via duck typing (`screenshot()` / `tap()`). The YOLO weight is loaded from `settings.root_dir / "yolo/multi.pt"` at the `YoloDetector(...)` call site inside `__init__` (`YoloDetector` accepts the full path verbatim — root resolution happens at the call site, not inside the detector); swap this expression (or subclass) when targeting a different dungeon model.

**Core loop** (`OnmyojiBot.run`):
1. `step_click_challenge(last_pos)` — taps the cached 挑战 position first if available, otherwise runs YOLO to locate it. After tapping, re-screens to confirm the button is gone; gives up after 3 consecutive unsuccessful taps (treated as "attempts exhausted, exit cleanly").
2. Sleep `battle_duration` seconds.
3. `step_wait_for_settlement()` — runs in two phases, each bounded by `BATTLE_TIMEOUT`. OCR target for the post-battle "tap-anywhere" prompt is the substring `继续` (not the full `点击屏幕继续`) because EasyOCR sometimes drops the leading `点` — verified empirically. Both phases sleep `POLL_INTERVAL` while 自动 is visible and `SETTLEMENT_POLL_INTERVAL` once it's gone (OCR call itself already costs ~2s):
   - **Phase 1 (battle in progress)**: polls YOLO for the 自动 button. While 自动 is visible, the battle is still running. Once 自动 disappears, OCR-checks for 继续 (returns `CONTINUE` immediately) and 本次通关时间 (taps it then breaks to Phase 2 — don't just break, since Phase 2's re-OCR can take many seconds to re-find the button due to OCR noise).
   - **Phase 2 (settlement)**: polls OCR for 继续 / 本次通关时间. 继续 returns `CONTINUE`. 本次通关时间 taps to advance the page, then re-screenshots and runs OCR once for 继续 — found → returns `CONTINUE`; not found → falls back to the outer loop. YOLO fallback: if 挑战 reappears mid-loop (game auto-dismissed the settlement chain), returns `CHALLENGE` to skip Step 3.
   Returns one of:
   - `SettlementState.CONTINUE` — found 继续 (i.e. the 点击屏幕继续 prompt), with the OCR hit dict
   - `SettlementState.CHALLENGE` — 挑战 reappeared on its own (auto-dismiss happened)
   - `SettlementState.TIMEOUT` — `BATTLE_TIMEOUT` exceeded
4. `step_click_continue(found)` — taps the settlement screen, then waits for 挑战 to reappear via YOLO. Re-taps 继续 if it's still visible.

**Detection pipeline**:
- **YOLO** (`lib/yolo.py`): `YoloDetector.find(img, class_id)` returns `((cx, cy), conf)` for the highest-confidence box of the requested class, or `None`. The model is multi-class — class IDs are defined in the `YoloEnum` IntEnum (`CHALLENGE = 0`, `AUTO = 1`). `find_challenge` / `find_auto` are convenience wrappers used throughout `OnmyojiBot`; `find_challenge` also prints a `[YOLO]` log line when it hits.
- **OCR** (`lib/ocr.py`): split into three methods:
  - `OcrReader.filter(results, img_shape, target, conf, region)` — pure filter over an existing results list; supports an optional `region=(x0, y0, x1, y1)` tuple in fractional image coordinates and returns `{text, score, cx, cy}` or `None`.
  - `OcrReader.find(img, target, conf, region)` — convenience wrapper that runs OCR then `filter`. Stateless; does NOT handle game-side popups.
  - `OcrReader.find_template(img, template, conf, region)` — OpenCV `TM_CCOEFF_NORMED` template match (no OCR involved). Returns the same `{score, cx, cy}` shape as `find`, designed as a fallback for when YOLO fails to locate the 挑战 button. `region` and `conf` semantics match `find` (fractional coords; `conf=None` falls back to `self.conf` — note that default is OCR-tuned at `0.3`, so callers usually want to pass a higher threshold like `0.9`). Currently exposed but **not yet wired into `OnmyojiBot`**.
- **Popup handling** (`OnmyojiBot._screen`): the bot owns the game-loop side effects. `_screen(img)` runs OCR and bakes in: (a) if 正在连接 is detected it re-screens in a loop until reconnected; (b) if 拒绝 appears in the lower 60% center region it taps it and re-screens. Returns `(possibly_updated_img, results)`. `OnmyojiBot._find` is the one-shot wrapper around `_screen` + `OcrReader.filter`. Use `_screen` directly when you need several `filter` queries against the same screen.

**Logging** (`settings.py`): on import, `settings.py` calls `logger.remove()` then `logger.add(sys.stderr, level=settings.log_level, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")`. Every entry point either imports `settings` directly or transitively through `lib.*`, so the sink is configured once at process start. Use `logger.info / warning / error` from `loguru`; do not use `print` for runtime output.

**ADB interface** (`lib/adb.py`): all device I/O goes through `subprocess.run(["adb", "-s", self.device, ...])`. `AdbClient.__init__` calls `_ensure_connected()`, which scans `adb devices` for `self.device` in `device` state and runs `adb connect` up to `retries` times before raising. All `subprocess.run` calls that capture text use `encoding="utf-8", errors="replace"` to avoid Windows GBK decode errors on adb daemon output. Two ADB call patterns:
- `adb exec-out screencap -p` → raw PNG bytes on stdout, decoded with `cv2.imdecode`. `screenshot()` retries `retries` times and only checks `result.stdout` (it does not surface stderr or returncode, so an offline device shows up as "Empty response").
- `adb shell input tap X Y` for taps. `tap()` adds ±30px jitter by default (pass `jitter=0` to disable).

**HDC interface** (`lib/hdc.py`): drop-in `AdbClient` replacement for HarmonyOS devices, selected when `settings.hdc_device` is set. Device I/O goes through `hdc -t <device> ...` (note `-t`, not adb's `-s`). The `hdc` binary is resolved once at import by `_resolve_hdc_bin()`: it prefers the repo-bundled `hwtools/hdc.exe` (`settings.root_dir / "hwtools"`, ships with the project so HiSuite/DevEco need not be installed), and only falls back to `shutil.which("hdc")` (then the bare name `hdc`) when the bundled binary is absent. The `which` fallback matters on Windows because a scoop-style `.cmd` shim has no `.exe`, and `subprocess` with `shell=False` calls `CreateProcess` which only accepts `.exe` — `shutil.which` applies `PATHEXT` to find the full `.cmd` path and avoid `WinError 2`. `_ensure_connected()` assumes USB-direct connection: it polls `hdc list targets` for the serial (no active `connect` — HDC can't dial a USB device) and raises after `retries`. Same utf-8/replace decoding as `AdbClient`. Two call patterns differ from ADB:
- Screenshot: `hdc shell snapshot_display -f /data/local/tmp/yys_hdc_screen.jpeg` writes to the device, then `hdc file recv` pulls it to a temp file (`tempfile.gettempdir()`) that's decoded with `cv2.imread`. The remote suffix **must be `.jpeg`** — `snapshot_display` rejects `.png` with "suffix must be .jpeg". HDC can't stream image bytes over stdout the way `adb exec-out screencap -p` does, so the round-trip through a file is unavoidable. The local temp file is deleted before each recv to avoid reading a stale frame.
- Tap: `hdc shell uinput -T -c X Y`. Same ±30px jitter as `AdbClient.tap`.

## Configuration

Runtime config lives in `settings.py` (pydantic-settings). All fields can be overridden by environment variables with the `YYS_` prefix or by entries in a `.env` file at the repo root (template: `.env.example`).

| Setting | Env var | Default | Purpose |
|---|---|---|---|
| `adb_device` | `YYS_ADB_DEVICE` | `127.0.0.1:16384` | Emulator ADB address |
| `adb_retries` | `YYS_ADB_RETRIES` | `3` | Connect / screenshot retry count (shared by ADB and HDC) |
| `hdc_device` | `YYS_HDC_DEVICE` | `""` | HarmonyOS HDC serial; non-empty switches the bot to HDC (USB-direct) |
| `yolo_conf` | `YYS_YOLO_CONF` | `0.5` | YOLO detection threshold |
| `ocr_conf` | `YYS_OCR_CONF` | `0.3` | EasyOCR confidence threshold |
| `log_level` | `YYS_LOG_LEVEL` | `INFO` | loguru sink level (TRACE/DEBUG/INFO/WARNING/ERROR/CRITICAL) |

Loop timing constants live in `main.py` (top of file) since they're tuned per-dungeon, not per-environment:

| Constant | Default | Purpose |
|---|---|---|
| `POLL_INTERVAL` | `0.5` | Sleep between polls while 自动 is visible (battle in progress) |
| `SETTLEMENT_POLL_INTERVAL` | `0.1` | Sleep between polls after 自动 disappears (OCR call itself already adds ~2s, so the explicit sleep is short) |
| `BATTLE_TIMEOUT` | `300` | Max time to wait for a battle to end (applied per phase) |
| `CHALLENGE_TIMEOUT` | `120` | Max time to find / dismiss 挑战 |

## Dependencies

Python is pinned to `>=3.12,<3.14`. Torch resolution is platform-conditional in `pyproject.toml`:
- **Windows / Linux** (the only supported runtime targets): `torch>=2.11.0` + `torchvision>=0.26.0` from the PyTorch CUDA 12.8 index (`[tool.uv.sources]` markers `sys_platform == 'linux' or sys_platform == 'win32'`). EasyOCR and Ultralytics both initialize on the GPU; `uv sync` without CUDA-capable GPU drivers will fail here.
- **Intel Mac** (development install only, not a runtime target): `torch>=2.2.2,<2.3` + `torchvision>=0.17.2,<0.18` resolved from PyPI (no CUDA). Used so the codebase is editable on a Mac; the bot itself can't run there because it needs an emulator + GPU.

Dev tools (`black`, `isort`) live in the `dev` dependency group; both are configured in `pyproject.toml` (line length 120, isort `profile = "black"`, black `target-version = ["py312", "py313"]`).
