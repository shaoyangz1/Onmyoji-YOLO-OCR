# Onmyoji-YOLO-OCR

自动化阴阳师副本挑战循环。通过 ADB 截图，使用多类 YOLO 检测挑战 / 自动按钮，EasyOCR 识别结算文字，完成自动点击流程。

## 环境要求

- Python 3.13+
- CUDA 12.8（PyTorch GPU 推理）
- ADB 已连接模拟器（默认 MuMu，地址 `127.0.0.1:16384`）
- [uv](https://github.com/astral-sh/uv) 包管理器

## 安装

```powershell
uv sync
```

## 使用

```powershell
uv run main.py
uv run main.py --runs 50 --battle-duration 7
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--runs` | 0（无限） | 挑战次数，0 为无限循环直到次数耗尽 |
| `--battle-duration` | 5 | 点击挑战后等待战斗开始的秒数 |

次数耗尽（连续 3 次点击挑战无响应）时自动退出。

## 工作原理

1. **点击挑战**：多类 YOLO 模型（`models/multi.pt`）检测挑战按钮并点击，成功坐标缓存供下次直接使用
2. **等待结算**：先用 YOLO 轮询"自动"按钮判断战斗进行中，"自动"消失后改用 OCR 检测"点击屏幕继续"或"本次通关时间"；过程中自动点穿"拒绝"等弹窗，遇到"正在连接"时等待重连
3. **点击继续**：点击结算画面，等待挑战按钮（YOLO）重新出现，完成一轮循环

## 其他配置

修改 `main.py` 顶部常量：

```python
ADB_DEVICE = "127.0.0.1:16384"  # 模拟器 ADB 地址（按 adb devices 输出调整）
YOLO_MODEL_PATH = "models/multi.pt"  # 多类 YOLO 权重（挑战 + 自动）
YOLO_CONF = 0.5                 # YOLO 检测置信度阈值
CONF = 0.3                      # OCR 最低置信度
BATTLE_TIMEOUT = 300            # 单战斗最长等待秒数
CHALLENGE_TIMEOUT = 120         # 寻找 / 消除挑战按钮的最长等待秒数
```
