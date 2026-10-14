"""Windows 上可跑的步态模拟器 (SimBoard)
=====================================

为什么要有这个东西: parametric_runner 的收帧、采样频率控制、摔倒检测、
位移门槛、奖励计算, 这些逻辑必须在 *上线到 Pi 之前* 就跑通并留下测试。
没有模拟器就只能在真机上试, 每试一次摔一次, 40 趟下来舵机该过热了。

设计原则: **模拟器只看舵机帧, 不看概念向量。**
   它和真机一样, 唯一的信息来源就是实际发出去的 18 个舵机位置和帧间隔。
   好处: 如果 ActionDecoder 的 5 维变换写错了, 模拟器会照实反映出来
   (概念说对称, 帧不对称, 走出来就偏), 而不是跟着概念一起错。

模型是"可解释的粗糙近似", 不是高保真动力学。所有系数都标注了
【待真机标定】—— 真机跑过 20 趟之后, 用实测 travel/偏航/晃动反标一遍,
这个模拟器就能用来预筛候选, 减少真机趟数。

物理链条 (全部从帧里可观测量推导):
    髋屈伸不对称 (hip_r - hip_l)  ->  转向   ->  横向漂移
    髋摆动峰峰值 swing_ptp         ->  步长   ->  前进速度
    膝盖峰峰值 knee_ptp            ->  抬脚高度 -> 打滑 -> 前进速度
    帧间隔                        ->  步频
    以上三者组合                   ->  晃动 -> 摔倒
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .backends import BoardBackend
from ..core.servo_map import (
    HIP_PITCH_COLS, TOTAL_SERVOS,
    COL_RIGHT_KNEE, COL_LEFT_KNEE,
)


# ---------------------------------------------------------------------------
# 可标定系数
# ---------------------------------------------------------------------------
@dataclass
class GaitConfig:
    """步态模型的全部旋钮。默认值是量级估计, 不是实测。"""

    # --- 转向: 每 100 单位的净髋不对称对应多少 deg/s 偏航 ---
    # 【待真机标定】实测: 给定 bias_correction=x, 走直线 3 米, 量末端横向偏移
    turn_deg_s_per_100asym: float = 6.0

    # --- 前进: 步长/步频 -> 速度 (cm/s) ---
    # 【待真机标定】v = stride_k * swing_ptp / dt_s
    # 标定依据: TonyPi 平地步行大约 5-10 cm/s。按 go.d6a 的 swing_ptp=72 pulse、
    # dt=80ms 反推, 取 8cm/s 对应 stride_k = 8 * 0.08 / 72 ≈ 0.0089。
    # (第一版随手写了 0.055, 算出来 49cm/s —— 那是小跑不是走路, 已修正。)
    stride_k: float = 0.009

    # --- 抬脚/打滑: 膝盖峰峰值低于该值就开始拖脚 ---
    knee_drag_threshold: float = 25.0     # 【待真机标定】pulse 单位
    slip_slope: float = 0.030             # 每低于阈值 1 pulse 增加多少打滑
    slip_floor: float = 0.05              # 平地上也有的基础打滑

    # --- 晃动 ---
    wobble_base: float = 0.20             # 平稳站着的晃动基线
    wobble_per_swing: float = 0.0060      # 每 1 pulse 髋摆动峰峰值增加的晃动
    wobble_swing_soft: float = 90.0       # 超过这个摆幅才开始线性加晃动
    wobble_per_turn: float = 0.010        # 每 1 deg/s 偏航增加的晃动
    wobble_drag: float = 0.012            # 拖脚本身的晃动贡献 (与打滑成正比)

    # --- 摔倒 ---
    fall_wobble_threshold: float = 0.85   # 晃动超过它就倒
    side_fall_turn_deg_s: float = 25.0    # 偏航这么大判侧摔

    # --- 随机性 (用于测试可复现性, 真机上是对未建模因素的粗建模) ---
    noise_sigma: float = 0.0              # 0 = 完全确定 (默认, 便于测试)

    def as_dict(self) -> Dict:
        return dict(self.__dict__)


# ---------------------------------------------------------------------------
@dataclass
class GaitObservation:
    """从一帧序列里提取的步态特征 (全部可观测)"""
    hip_r: float = 500.0
    hip_l: float = 500.0
    swing_ptp: float = 0.0        # 髋屈伸摆动峰峰值 (步长代理)
    knee_ptp: float = 0.0         # 膝盖摆动峰峰值 (抬脚高度代理)
    mean_dt_ms: float = 100.0
    net_asym: float = 0.0         # (hip_r - hip_l)/2

    def as_dict(self) -> Dict:
        return dict(self.__dict__)


def observe_gait(frames: Sequence[Sequence[float]],
                 times: Sequence[float]) -> GaitObservation:
    """从帧序列提取步态特征。真机上等价于"看这一趟的实际舵机轨迹"。"""
    if not frames:
        return GaitObservation()
    arr = np.asarray(frames, dtype=float)
    hr = arr[:, HIP_PITCH_COLS[0]]
    hl = arr[:, HIP_PITCH_COLS[1]]
    kr = arr[:, COL_RIGHT_KNEE]
    kl = arr[:, COL_LEFT_KNEE]
    swing_ptp = float(max(np.ptp(hr), np.ptp(hl)))
    knee_ptp = float(max(np.ptp(kr), np.ptp(kl)))
    mean_dt = float(np.mean([t for t in times if t and t > 0])) if np.any(times) else 100.0
    hip_r, hip_l = float(np.mean(hr)), float(np.mean(hl))
    return GaitObservation(
        hip_r=hip_r, hip_l=hip_l,
        swing_ptp=swing_ptp, knee_ptp=knee_ptp,
        mean_dt_ms=mean_dt,
        net_asym=0.5 * (hip_r - hip_l),
    )


# ---------------------------------------------------------------------------
class SimBoard(BoardBackend):
    """模拟舵机板。

    关键: **模拟时钟按被告知的 duration 推进, 不按真实 sleep 时间推进。**
    所以 Windows 上 15ms 的 sleep 粒度不会让模拟结果随机 —— 测试是可复现的。
    (代价: SimBoard 上的 duration_s 是" commanded time "不是墙钟时间,
     只用于奖励里的速度项, 这正是我们想要的语义。)
    """

    def __init__(self, config: Optional[GaitConfig] = None, seed: int = 0,
                 realtime: bool = False):
        """
        realtime : True 时按帧间隔真实 sleep (交互跑时有"手感");
                   False (默认) 完全不 sleep —— 模拟时钟本来就只认 duration,
                   sleep 纯属装饰。批量扫 243 个候选时 False 比 True 快 100 倍。
        """
        self.config = config or GaitConfig()
        self.realtime = bool(realtime)
        self._rng = np.random.default_rng(seed)
        self.reset()

    # ---- 状态 ----
    def reset(self) -> None:
        self.positions = [500.0] * TOTAL_SERVOS
        self.frames_sent = 0
        self.sim_time_ms = 0.0            # 按 duration 累加
        self.wall_start = None
        self.wall_elapsed = 0.0
        self._last_commanded = [500.0] * TOTAL_SERVOS
        self._imu = (0.0, 0.0, 9.81)
        self.aborted = False
        self.abort_reason = ""

    # ---- BoardBackend 接口 ----
    def send_frame(self, pulses: Sequence[float], duration_ms: float) -> None:
        if len(pulses) != TOTAL_SERVOS:
            raise ValueError(f"期望 {TOTAL_SERVOS} 个舵机, 收到 {len(pulses)}")
        if self.wall_start is None:
            self.wall_start = time.perf_counter()
        self.positions = [float(p) for p in pulses]
        self._last_commanded = [float(p) for p in pulses]
        self.sim_time_ms += float(duration_ms)
        self.frames_sent += 1
        # 真实 sleep 保留, 但只用于让交互跑有"手感", 不参与任何计算 ——
        # 计算只用 sim_time_ms。批量测试请用 realtime=False (默认)。
        if self.realtime and duration_ms > 0:
            time.sleep(min(duration_ms, 50) / 1000.0)
        self._imu = self._imu_noise()

    def read_imu(self) -> Tuple[float, float, float]:
        return self._imu

    def read_position(self, servo_id: int) -> Optional[int]:
        if 1 <= servo_id <= TOTAL_SERVOS:
            return int(round(self.positions[servo_id - 1]))
        return None

    def reset_pose(self) -> None:
        self.send_frame([500.0] * TOTAL_SERVOS, 300)

    def close(self) -> None:
        if self.wall_start is not None:
            self.wall_elapsed = time.perf_counter() - self.wall_start

    # ---- 模拟细节 ----
    def _imu_noise(self) -> Tuple[float, float, float]:
        c = self.config
        if c.noise_sigma <= 0:
            return (0.0, 0.0, 9.81)
        n = self._rng.normal(0.0, c.noise_sigma, 3)
        return (float(n[0]), float(n[1]), float(abs(n[2]) + 9.81))

    # ---- 收尾: 由一整趟推结果 (runner 调它, BoardBackend 之外的方法) ----
    def summarize(self, sent_frames: List[List[float]],
                  sent_times: List[float],
                  max_seconds: float = 30.0) -> Dict:
        """根据实际发出去的帧, 算出这一趟的 outcome。

        返回 dict: travel_cm / lateral_cm / yaw_rate / wobble / fall_kind /
                   gait (GaitObservation 的可观测特征)
        """
        c = self.config
        if not sent_frames:
            return dict(travel_cm=0.0, lateral_cm=0.0, yaw_rate_deg_s=0.0,
                        wobble=0.0, fall_kind="none",
                        gait=GaitObservation().as_dict(), slip=1.0)

        g = observe_gait(sent_frames, sent_times)
        duration_s = self.sim_time_ms / 1000.0
        if duration_s <= 0:
            duration_s = 1e-6

        # ---- 打滑: 抬脚不够就拖脚 ----
        drag = max(0.0, c.knee_drag_threshold - g.knee_ptp)
        slip = min(0.9, c.slip_floor + c.slip_slope * drag)

        # ---- 前进速度 ----
        dt_s = max(g.mean_dt_ms / 1000.0, 1e-6)
        v = c.stride_k * g.swing_ptp / dt_s * (1.0 - slip)
        travel_cm = v * duration_s

        # ---- 转向 -> 横向漂移 ----
        # 净不对称 (pulse) 归一成 deg/s。髋屈伸差 100 pulse 视作 "完全不对称"。
        yaw_rate = c.turn_deg_s_per_100asym * g.net_asym / 100.0
        if abs(yaw_rate) < 1e-6:
            lateral_cm = 0.0
        else:
            # 等速圆弧的弦偏: 前进速度 v、偏航角速度 w, 时长 T
            lateral_cm = abs((v / math.radians(yaw_rate)) * (1.0 - math.cos(math.radians(yaw_rate) * duration_s)))

        # ---- 晃动 ----
        wobble = c.wobble_base
        if g.swing_ptp > c.wobble_swing_soft:
            wobble += c.wobble_per_swing * (g.swing_ptp - c.wobble_swing_soft)
        wobble += c.wobble_per_turn * abs(yaw_rate)
        wobble += c.wobble_drag * slip * 10.0

        # ---- 摔倒 ----
        fall_kind = "none"
        if wobble > c.fall_wobble_threshold:
            if abs(yaw_rate) > c.side_fall_turn_deg_s:
                fall_kind = "side"
            elif g.hip_r > g.hip_l:
                fall_kind = "back"
            else:
                fall_kind = "front"

        return dict(
            travel_cm=travel_cm,
            lateral_cm=lateral_cm,
            yaw_rate_deg_s=yaw_rate,
            wobble=min(1.0, wobble),
            fall_kind=fall_kind,
            gait=g.as_dict(),
            slip=slip,
            duration_s=duration_s,
            v_cm_s=v,
        )
