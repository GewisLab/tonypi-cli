"""parametric_runner —— 运行时参数化执行器 + 模拟器测试闭环。

公开接口:
  ParametricRunner   概念向量 -> 内存变换 -> 流式执行 -> 结构化结果
  SimBoard           Windows 行为模拟器
  SerialBoard        树莓派真机后端 (懒加载 Hiwonder SDK)
  RunResult / compute_reward / check_travel_gate
"""
from .backends import BoardBackend, BoardError, NullBoard, SerialBoard
from .gait_sim import GaitConfig, GaitObservation, SimBoard, observe_gait
from .parametric_runner import (
    ConceptOutOfBounds, ParametricRunner, TelemetryEstimator,
    DeadReckoningEstimator, SimEstimator,
)
from .reward import (
    MIN_TRAVEL_CM, RunResult, check_travel_gate, compute_reward,
)

__all__ = [
    "BoardBackend", "BoardError", "NullBoard", "SerialBoard",
    "GaitConfig", "GaitObservation", "SimBoard", "observe_gait",
    "ParametricRunner", "ConceptOutOfBounds",
    "TelemetryEstimator", "DeadReckoningEstimator", "SimEstimator",
    "RunResult", "compute_reward", "check_travel_gate", "MIN_TRAVEL_CM",
]
