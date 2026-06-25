import sys
from pathlib import Path

from loguru import logger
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
        description="设备操作失败时的最大重试次数(连接 / 截屏共用,ADB 与 HDC 通用)",
    )

    # HDC (HarmonyOS)
    hdc_device: str = Field(
        default="",
        description="鸿蒙设备 HDC 序列号;非空时改走 HDC 逻辑(USB 直连),按 `hdc list targets` 输出填写",
    )

    # YOLO
    yolo_conf: float = Field(
        default=0.5,
        description="YOLO 检测的最低置信度阈值",
    )

    # OCR
    ocr_conf: float = Field(
        default=0.3,
        description="EasyOCR 文本识别的最低置信度阈值",
    )

    # Logging
    log_level: str = Field(
        default="INFO",
        description="loguru 输出级别(TRACE/DEBUG/INFO/WARNING/ERROR/CRITICAL)",
    )


settings = Settings()

logger.remove()
logger.add(
    sys.stderr,
    level=settings.log_level,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
)
