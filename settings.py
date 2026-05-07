from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """全局配置;字段可由同名环境变量(前缀 `YYS_`)或根目录 `.env` 覆盖。"""

    model_config = SettingsConfigDict(env_prefix="YYS_", env_file=ROOT_DIR.joinpath(".env"), extra="ignore")

    # Paths
    root_dir: Path = Field(
        default=ROOT_DIR,
        description="项目根目录(settings.py 所在目录),用于解析其他相对路径",
    )

    # ADB
    adb_device: str = Field(
        default="127.0.0.1:16384",
        description="模拟器 ADB 地址,按 `adb devices` 输出调整",
    )
    adb_retries: int = Field(
        default=3,
        description="ADB 操作失败时的最大重试次数(连接 / 截屏共用)",
    )

    # YOLO
    yolo_model_path: str = Field(
        default="yolo/multi.pt",
        description="多类 YOLO 权重路径(挑战 + 自动)",
    )
    yolo_conf: float = Field(
        default=0.5,
        description="YOLO 检测的最低置信度阈值",
    )

    # OCR
    ocr_conf: float = Field(
        default=0.3,
        description="EasyOCR 文本识别的最低置信度阈值",
    )


settings = Settings()
