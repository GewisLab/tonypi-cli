"""一轮行走的结果与奖励
====================

为什么要专门一个文件: 奖励函数的每一项在真机和模拟器上都必须 *同一套代码*。
如果 runner 里算一遍、auto_tune 里再算一遍, 两边迟早对不上, 那种 bug 极难查。

两个设计约束, 都是从"优化器会钻空子"出发的:

1. **位移硬门槛 (travel gate)**
   reward = 直行 + 快 - 晃动 - 摔倒惩罚。这个式子有一族退化解:
   *原地小碎步* —— 脚在地上蹭、不往前挪。直行度满分(横向零偏移)、
   晃动趋零、也不会摔。优化器会很漂亮地收敛到 "假装走路"。
   所以位移不达标的候选, reward 直接判 None (不是给低分), 让上层知道
   "这次数据不可用" 而不是 "这次走得很差"。

2. **摔倒与超时是两种不同的失败**
   摔倒 = 物理上失败了, 但要给一个确定的低分让 BO 知道这片区域不能去;
   超时/丢帧 = 工程失败, 不该当成"走得好或差"塞进训练集。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


# 位移门槛: 低于这个值认为"没有真的在走" (厘米)。
# 20cm x 20cm 场地、单趟 20-30 秒, 15cm 是刻意放松的下限 —— 真机上鞋底打滑
# 和原地晃动都能吃掉一截, 定太紧会把正常候选也毙掉。
MIN_TRAVEL_CM = 15.0

# 奖励权重 (对应 Optimizer/CLI 里的 stability/straightness/speed 三元组)
W_STRAIGHTNESS = 0.40
W_PROGRESS = 0.30
W_WOBBLE = 0.20
W_FALL = 0.10


@dataclass
class RunResult:
    """一轮行走的完整记录。字段名即语义, 不缩写。"""

    concept: np.ndarray
    frames: list = field(default_factory=list)
    times: list = field(default_factory=list)

    # ---- 遥测 ----
    travel_cm: float = 0.0            # 前进方向净位移
    lateral_cm: float = 0.0           # 横向偏移 (偏离直线的距离)
    yaw_rate_deg_s: float = 0.0       # 平均偏航角速度
    wobble: float = 0.0               # IMU 导出的晃动强度 (0-1)
    fall_kind: str = "none"           # none | front | back | side
    duration_s: float = 0.0
    frames_sent: int = 0

    # ---- 判定 ----
    gate_passed: bool = False
    gate_reason: str = ""
    reward: Optional[float] = None
    diagnostics: Dict = field(default_factory=dict)

    @property
    def fell(self) -> bool:
        return self.fall_kind != "none"

    def to_feedback_dict(self, action_id: str = "runner") -> Dict:
        """转成 feedback 库能吃的 dict (入库/分析用)"""
        return {
            "action_id": action_id,
            "concept": [float(v) for v in np.asarray(self.concept).ravel()],
            "rating": None,
            "direction_bias": None,
            "stability": None,
            "fell_down": self.fell,
            "notes": (f"[runner] travel={self.travel_cm:.1f}cm "
                      f"lat={self.lateral_cm:+.1f}cm wobble={self.wobble:.2f} "
                      f"fall={self.fall_kind} reward={self.reward} "
                      f"gate={self.gate_reason or 'ok'}"),
            "travel_cm": round(self.travel_cm, 3),
            "lateral_cm": round(self.lateral_cm, 3),
            "wobble": round(self.wobble, 4),
            "fall_kind": self.fall_kind,
            "reward": self.reward,
            "gate_passed": self.gate_passed,
            "duration_s": round(self.duration_s, 3),
            "frames_sent": self.frames_sent,
            "source": "parametric_runner",
        }


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def check_travel_gate(result: "RunResult",
                      min_travel_cm: float = MIN_TRAVEL_CM) -> tuple:
    """位移门槛。返回 (是否通过, 原因)。"""
    if result.fell:
        return False, f"摔倒({result.fall_kind})"
    if result.travel_cm < min_travel_cm:
        return False, (f"位移不足 {result.travel_cm:.1f}cm < {min_travel_cm:.1f}cm "
                       f"(疑似原地晃动/打滑)")
    return True, ""


def _raw_reward(result: "RunResult") -> float:
    """纯公式分 (不含门槛)。门槛前后的唯一分界就在这儿。"""
    # 直行度: 用"走完全程后偏离直线多远"归一。同距离下偏得越少越好。
    # 参考 40cm 行程偏 40cm = 完全打横, 给 0 分。
    straightness = _clip01(1.0 - abs(result.lateral_cm) / 40.0)

    # 前进速度: 20cm 场地 30 秒内走完算满分 (约 0.67 cm/s)
    progress = _clip01((result.travel_cm / max(result.duration_s, 1e-6)) / 0.67)

    wobble_penalty = _clip01(result.wobble)

    reward = (W_STRAIGHTNESS * straightness
              + W_PROGRESS * progress
              - W_WOBBLE * wobble_penalty)
    if result.fell:
        reward -= W_FALL
    return float(reward)


def hypothetical_reward(result: "RunResult") -> Optional[float]:
    """假设没有位移门槛, 这个候选在公式上能拿多少分。

    **只用于诊断/演示**, 不参与任何真实评分 —— 真正的 reward 永远是
    compute_reward() 那个过完门槛的值。存在的目的是能回答
    "门槛到底拦下了什么": 如果被拦的候选公式分很高, 说明公式本身有退化解,
    门槛是真的在干活, 不是在摆样子。
    """
    return _raw_reward(result)


def compute_reward(result: "RunResult",
                   min_travel_cm: float = MIN_TRAVEL_CM) -> "RunResult":
    """原地计算 reward 并回填 gate 判定。返回同一个 result (链式调用)。"""
    ok, reason = check_travel_gate(result, min_travel_cm)
    result.gate_passed = ok
    result.gate_reason = reason
    if not ok:
        # 门槛不过 = 数据不可用, reward 置 None, 不要塞进训练集
        result.reward = None
        return result

    result.reward = _raw_reward(result)
    return result
