# Onmyoji-YOLO-OCR

自动化阴阳师副本挑战循环。通过 ADB 截图，使用多类 YOLO 检测挑战 / 自动按钮，EasyOCR 识别结算文字，完成自动点击流程。

## 环境要求

- Python（`>=3.12,<3.14`）
  - **Windows / Linux**：建议 3.13，配合 CUDA 12.8 PyTorch GPU 推理
  - **Intel Mac**（仅开发安装）：固定 3.12 + PyPI torch 2.2.x，不跑 GPU
- CUDA 12.8（仅 Windows / Linux 运行时;EasyOCR、Ultralytics 均在 GPU 上初始化)
- 设备二选一：
  - **ADB 模拟器**（默认 MuMu,地址 `127.0.0.1:16384`)
  - **鸿蒙真机**：`hdc` 工具已在 PATH，USB 直连且 `hdc list targets` 能列出设备序列号（安装见下文）
- [uv](https://github.com/astral-sh/uv) 包管理器

## 安装

```powershell
uv sync
```

### 安装 hdc（仅鸿蒙真机需要）

`hdc`（HarmonyOS Device Connector）是鸿蒙的设备连接工具，相当于安卓的 `adb`。两种获取方式：

- **轻量(推荐)**：装[华为手机助手 HiSuite](https://consumer.huawei.com/cn/support/hisuite/)，它自带 `hdc.exe`(路径形如 `C:\Program Files (x86)\HiSuite\hwtools\hdc.exe`)，无需下载完整 IDE。
- **完整**：装 [DevEco Studio](https://developer.huawei.com/consumer/cn/deveco-studio/) 或其 Command Line Tools，`hdc` 在其 `sdk/.../toolchains` 目录下。

拿到 `hdc.exe` 后让它进 PATH（任选其一）：

```powershell
# 方式 A：直接把所在目录加进用户 PATH（永久）
setx PATH "$env:PATH;C:\Program Files (x86)\HiSuite\hwtools"

# 方式 B：用 scoop 建 shim 指向它（无需改 PATH）
scoop shim add hdc "C:\Program Files (x86)\HiSuite\hwtools\hdc.exe"
```

验证：USB 连上手机(开启「USB 调试」)后 `hdc list targets` 能列出序列号即可。

## 使用

```powershell
uv run main.py
uv run main.py --runs 50 --battle-duration 7
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--runs` | 0（无限） | 挑战次数，0 为无限循环直到次数耗尽 |
| `--battle-duration` | 3 | 点击挑战后等待战斗开始的秒数 |

次数耗尽（连续 3 次点击挑战无响应）时自动退出。

默认走 ADB 模拟器。要切换到鸿蒙真机,设置 `YYS_HDC_DEVICE` 为 `hdc list targets` 列出的序列号(或写入 `.env`),程序即自动改用 USB 直连的 HDC 逻辑,其余流程不变：

```powershell
$env:YYS_HDC_DEVICE = "<hdc 序列号>"; uv run main.py
```

## 工作原理

1. **点击挑战**：多类 YOLO 模型（`yolo/multi.pt`）检测挑战按钮并点击，成功坐标缓存供下次直接使用
2. **等待结算**：先用 YOLO 轮询"自动"按钮判断战斗进行中,"自动"消失后切到 OCR 阶段——检测到"本次通关时间"立即点击翻页,检测到"继续"(`点击屏幕继续`的子串)返回上层进入下一步;若中途"挑战"按钮直接重新出现则跳过点继续步骤。过程中自动点穿"拒绝"弹窗,遇到"正在连接"等待重连
3. **点击继续**：点击结算画面，等待挑战按钮（YOLO）重新出现，完成一轮循环

## 项目结构

```
main.py        # OnmyojiBot 类与 CLI 入口（编排层）
settings.py    # pydantic-settings 配置（支持 .env / 环境变量覆盖）
lib/
  adb.py       # AdbClient：连接 / 截屏 / 点击
  hdc.py       # HdcClient：鸿蒙设备版 AdbClient（接口一致）
  yolo.py      # YoloDetector：多类按钮检测
  ocr.py       # OcrReader：EasyOCR 包装 + 结果筛选 + 模板匹配回退
  models.py    # SettlementState、YoloEnum 枚举
yolo/
  multi.pt     # 多类 YOLO 权重（挑战 + 自动）
```

> `OcrReader.find_template(img, template, conf, region)` 用 OpenCV `TM_CCOEFF_NORMED` 在截图中匹配模板,返回与 `find` 同形的 `{score, cx, cy}`,设计为 YOLO 找不到挑战按钮时的回退方案。已就绪但尚未接入主循环。

## 配置

运行时配置集中在 `settings.py`，所有字段都可通过 `YYS_` 前缀的环境变量或根目录 `.env`（模板：`.env.example`）覆盖：

| 配置项 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `adb_device` | `YYS_ADB_DEVICE` | `127.0.0.1:16384` | 模拟器 ADB 地址 |
| `adb_retries` | `YYS_ADB_RETRIES` | `3` | 连接 / 截屏失败重试次数（ADB 与 HDC 共用） |
| `hdc_device` | `YYS_HDC_DEVICE` | `""` | 鸿蒙 HDC 序列号；非空时改走 HDC（USB 直连），见 `hdc list targets` |
| `yolo_conf` | `YYS_YOLO_CONF` | `0.5` | YOLO 检测置信度阈值 |
| `ocr_conf` | `YYS_OCR_CONF` | `0.3` | OCR 文本识别置信度阈值 |
| `log_level` | `YYS_LOG_LEVEL` | `INFO` | loguru 输出级别(TRACE/DEBUG/INFO/WARNING/ERROR/CRITICAL) |

副本相关的循环参数（按副本调整，不属于环境配置）写在 `main.py` 顶部：

```python
POLL_INTERVAL = 0.5              # 战斗中(自动可见)轮询间隔(秒)
SETTLEMENT_POLL_INTERVAL = 0.1   # 自动消失后等待结算屏轮询间隔(秒,OCR 单次调用已耗时 ~2s)
BATTLE_TIMEOUT = 300             # 单次战斗等待结算最长时间(秒,按阶段独立计算)
CHALLENGE_TIMEOUT = 120          # 定位 / 关闭"挑战"按钮最长时间(秒)
```

## 开发

代码格式 / 排序工具在 `dev` 依赖组(line-length 120),`isort` 必须先跑(让 black 把重排后的 import 行重新断行):

```powershell
uv run isort .
uv run black .
```
