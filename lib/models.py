from enum import IntEnum, StrEnum


class SettlementState(StrEnum):
    """`step_wait_for_settlement` 的返回状态:决定主循环走第 3 步、跳过、还是中止。"""

    CONTINUE = "continue"  # '继续' found, needs tapping
    CHALLENGE = "challenge"  # '挑战' appeared directly, settlement already dismissed
    TIMEOUT = "timeout"  # battle timed out


class YoloClass(IntEnum):
    """多类 YOLO 模型的 class index,值必须与训练 dataset YAML 中的顺序保持一致。"""

    CHALLENGE = 0  # '挑战'
    AUTO = 1  # '自动'
