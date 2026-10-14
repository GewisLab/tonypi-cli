"""parametric_runner —— 运行时参数化执行器
=========================================

这是 RSI 闭环的第 1 档, 也是唯一的地基。它回答一个问题:

    **能不能不落盘, 直接在内存里改 5 个概念参数, 然后把姿态流式发给舵机?**

能。动作组的变换逻辑 `ActionDecoder.decode()` 本来就在内存里返回 (frames, times),
落盘的只是外面包的一层 `decode_to_file()`。所以本模块不重写任何变换数学 ——
直接复用 core/encoder.py 里那套已经跑过 108 个官方动作组验证的代码。

和官方 `ActionGroupControl.runAction` 的三个关键差别:

  1. **不落盘**: 基准动作只在 __init__ 读一次, 之后每趟都是内存里变换完直接发。
     官方是每次 runAction 都 sqlite3.connect 打开 d6a 文件。
  2. **一个串口包发 18 个舵机**: 官方是 for 循环发 18 个单舵机包
     (ActionGroupControl.py:124-129), 那是串口拥塞和帧间抖动的来源。
  3. **边发边采**: 摔倒立刻停 (而不是把整个动作组跑完),
     采样频率有上限 (舵机回读是阻塞的请求-应答, 不能在帧循环里全读)。

用法 (Windows 开发, 用模拟器):
    from tonypi_cli.robot import ParametricRunner, SimBoard
    runner = ParametricRunner("tonypi_cli/ActionGroups/go.d6a", SimBoard())
    res = runner.run([0.0, 1.0, 1.0, 1.0, 1.0])
    print(res.travel_cm, res.reward, res.gate_reason)

用法 (树莓派真机, 上层代码一行不改):
    from tonypi_cli.robot import ParametricRunner, SerialBoard
    runner = ParametricRunner("go.d6a", SerialBoard(sdk_path="/home/pi/TonyPi"))
"""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.encoder import (
    ActionDecoder, BIAS_CORRECTION_SLACK, CONCEPT_BOUNDS, CONCEPT_DIMENSIONS,
)
from ..core.servo_map import TOTAL_SERVOS
from .backends import BoardBackend
from .gait_sim import observe_gait
from .reward import RunResult, compute_reward, check_travel_gate, MIN_TRAVEL_CM


class ConceptOutOfBounds(ValueError):
    """概念向量越界。抛异常而不是静默裁剪: 静默裁会让 BO 重复采样同一点。"""


class StepLimitExceeded(Warning):
    pass


# ---------------------------------------------------------------------------
# 遥测估计: 把"发出去的帧 + 采到的 IMU"变成 travel/lateral/wobble
# ---------------------------------------------------------------------------
class TelemetryEstimator(ABC):
    """真机和模拟器各自不同的"怎么量这一趟走了多远"。"""

    @abstractmethod
    def estimate(self, sent_frames: List[List[float]],
                 sent_times: List[float],
                 imu_samples: List[Tuple[float, float, float]]) -> Dict:
        """返回 dict: travel_cm / lateral_cm / yaw_rate_deg_s / wobble / fall_kind"""


class SimEstimator(TelemetryEstimator):
    """模拟器: 直接问 SimBoard 要结论 (它看得见全部帧)。"""

    def __init__(self, sim_board):
        self._sim = sim_board

    def estimate(self, sent_frames, sent_times, imu_samples) -> Dict:
        return self._sim.summarize(sent_frames, sent_times)


class DeadReckoningEstimator(TelemetryEstimator):
    """真机兜底估计器: 只用 IMU 双积分 + 舵机位置回读。

    ⚠ 诚实边界: 加速度计双积分漂移很大, 30 秒下来 travel 只能当
    "到底动没动 / 动了大约多少" 的量级参考, **不能当精确位移**。
    精确位移必须上相机 (巡线偏移 / AprilTag 距离), 那是下一步的事。
    这里先保证闭环能跑起来 + 摔倒能判。
    """

    def __init__(self, imu_rate_hz: float = 50.0):
        self.dt = 1.0 / imu_rate_hz

    def estimate(self, sent_frames, sent_times, imu_samples) -> Dict:
        if not imu_samples:
            return dict(travel_cm=0.0, lateral_cm=0.0, yaw_rate_deg_s=0.0,
                        wobble=1.0, fall_kind="unknown")
        ax = np.array([s[0] for s in imu_samples], dtype=float)
        ay = np.array([s[1] for s in imu_samples], dtype=float)
        az = np.array([s[2] for s in imu_samples], dtype=float)

        # 姿态: 偏离竖直的角度。水平 = pitch/roll 接近 0, **不是摔倒**。
        # (不要抄官方 Fall_and_Stand 的 abs(angle)<10 判前倒, 那会把站着判成倒)
        pitch = math.degrees(math.atan2(ax[-1], az[-1])) if az[-1] != 0 else 90.0
        roll = math.degrees(math.atan2(ay[-1], az[-1])) if az[-1] != 0 else 90.0

        fall_kind = "none"
        if abs(pitch) >= abs(roll):
            if abs(pitch) >= ParametricRunner.FALL_TILT_DEG:
                fall_kind = "front" if ax[-1] < 0 else "back"
        elif abs(roll) >= ParametricRunner.FALL_TILT_DEG:
            # 官方 Fall_and_Stand 不管侧摔, 这里必须管 —— 见台账 V1.02 附节
            fall_kind = "side"

        # 去重力后积分 (粗粒度)
        g = np.linalg.norm([ax.mean(), ay.mean(), az.mean()]) or 9.81
        ax_lin = (ax - g * math.sin(math.radians(pitch)))
        ay_lin = (ay + g * math.sin(math.radians(roll)))

        def _net_disp(a) -> float:
            v = np.cumsum(a) * self.dt
            return float(np.sum(v) * self.dt) * 100.0     # m -> cm

        travel_cm = max(0.0, _net_disp(ax_lin))
        lateral_cm = abs(_net_disp(ay_lin))

        sway = float(np.std(ax_lin) + np.std(ay_lin))
        wobble = min(1.0, 0.15 + sway * 0.5)
        return dict(travel_cm=travel_cm, lateral_cm=lateral_cm,
                    yaw_rate_deg_s=0.0, wobble=wobble, fall_kind=fall_kind)


# ---------------------------------------------------------------------------
class ParametricRunner:
    """概念向量 -> 内存变换 -> 流式执行 -> 结构化结果。全程不碰磁盘。"""

    def __init__(
        self,
        base_action: str,
        board: BoardBackend,
        estimator: Optional[TelemetryEstimator] = None,
        sample_every: int = 5,
        sample_servos: Tuple[int, ...] = (2, 3, 8, 9),
        max_seconds: float = 30.0,
        min_seconds: float = 5.0,
        min_travel_cm: float = MIN_TRAVEL_CM,
    ):
        """
        base_action    : 基准动作组 (d6a 路径)。只在启动时读一次。
        board          : SimBoard (Windows) 或 SerialBoard (Pi)
        estimator      : 遥测估计器。默认自动选: 传了 SimBoard 就用 SimEstimator,
                         否则用 DeadReckoningEstimator
        sample_every   : 每 N 帧采一次 IMU/舵机。默认 5。
                         按 100ms/帧算 = 50ms 一次 = 20Hz。
                         真机上舵机回读是阻塞的请求-应答, 这个数别调太小 ——
                         18 个舵机逐帧全读会把帧率直接打崩。
        sample_servos  : 要回读的舵机 id (越少越快)。默认 4 个髋/膝。
        max_seconds    : 单趟安全上限, 到点停发 (防止动作组异常长转)
        min_seconds    : 单趟最短时长。步态动作组通常只有 0.8-1.4 秒
                         (如 go.d6a 10 帧 x 80ms), 不循环的话一趟 1 秒就结束,
                         根本测不出什么。默认循环到 5 秒以上。
        min_travel_cm  : 位移门槛, 见 reward.py
        """
        self.board = board
        self.max_seconds = float(max_seconds)
        self.min_seconds = float(min_seconds)
        self.min_travel_cm = float(min_travel_cm)
        self.sample_every = max(1, int(sample_every))
        self.sample_servos = tuple(sample_servos)

        # 基准动作: 读一次, 之后全在内存
        self.decoder = ActionDecoder(base_action)
        if not self.decoder.base_frames:
            raise ValueError(f"基准动作组没有帧: {base_action}")
        self.base_action = base_action
        self.base_gait = self.decoder.base_statistics

        if estimator is None:
            estimator = self._auto_estimator(board)
        self.estimator = estimator

        # 统计 (跨趟累积)
        self.runs: List[RunResult] = []

    @staticmethod
    def _auto_estimator(board: BoardBackend) -> TelemetryEstimator:
        """按 board 类型自动挑估计器 —— 这样上层不需要知道底下是谁。"""
        from .gait_sim import SimBoard
        if isinstance(board, SimBoard):
            return SimEstimator(board)
        return DeadReckoningEstimator()

    # ------------------------------------------------------------------
    # 边界来自**本 runner 绑定的基准动作**, 不是全局常量:
    # bias_correction 的合法范围随基准动作的 hip_asymmetry 变
    # (见 core/encoder.py 的 bias_correction_bounds)。
    @property
    def bounds(self) -> Dict[str, Tuple[float, float]]:
        return self.decoder.bounds

    def clamp_concept(self, concept: Sequence[float]) -> np.ndarray:
        """裁剪到合法范围。给"优化器 proposals 前"用, 不给 run() 里用。"""
        arr = np.asarray(concept, dtype=float).ravel()
        out = np.empty(len(CONCEPT_DIMENSIONS), dtype=float)
        for i, name in enumerate(CONCEPT_DIMENSIONS):
            lo, hi = self.bounds[name]
            out[i] = min(hi, max(lo, float(arr[i])))
        return out

    def validate_concept(self, concept: Sequence[float]) -> np.ndarray:
        """越界就抛。run() 用的是这个, 不是 clamp —— 静默裁剪会让 BO 重复采样同一点。"""
        arr = np.asarray(concept, dtype=float).ravel()
        if arr.size != len(CONCEPT_DIMENSIONS):
            raise ConceptOutOfBounds(
                f"概念向量应为 {len(CONCEPT_DIMENSIONS)} 维 "
                f"{CONCEPT_DIMENSIONS}, 收到 {arr.size} 维")
        for i, name in enumerate(CONCEPT_DIMENSIONS):
            lo, hi = self.bounds[name]
            if not (lo <= arr[i] <= hi):
                raise ConceptOutOfBounds(
                    f"{name}={arr[i]:.4f} 越界 (应在 [{lo}, {hi}])")
        return arr

    # ------------------------------------------------------------------
    def run(self, concept: Sequence[float],
            action_id: str = "runner") -> RunResult:
        """跑一趟。返回 RunResult (含 reward / gate 判定)。全程不写磁盘。"""
        concept = self.validate_concept(concept)

        # 每趟开始先复位 board: SimBoard 的 sim_time_ms 是累加的, 不复位的话
        # 第二趟的 duration 会把第一趟的算进去 (实测: 连跑三趟 duration 变 8/16/25s,
        # 横向偏移被 1-cos(wT) 振荡吃掉变成 ~0)。真机上这一步对应
        # "回到站立中位再试下一个候选", 本来也该有。
        if hasattr(self.board, "reset"):
            self.board.reset()

        # 1) 内存变换 (复用 core/encoder.py, 不落盘)
        frames, times = self.decoder.decode(concept)

        # 2) 流式发送 + 采样。
        #    步态动作组只有 0.8-1.4 秒, 必须循环到 min_seconds 才有意义的一趟。
        sent_frames: List[List[float]] = []
        sent_times: List[float] = []
        imu_samples: List[Tuple[float, float, float]] = []
        elapsed = 0.0
        cycles = 0
        aborted_by_fall = False

        while elapsed < self.min_seconds:
            # min_seconds 是下限, 到点不准提前中断; max_seconds 是安全上限, 到点必须停。
            # 循环以一个完整步态周期为粒度, 所以实际时长会在 min_seconds 附近
            # 上浮不到一个周期 (go.d6a 是 0.8s) —— 这是有意的, 半个周期没意义。
            if elapsed >= self.max_seconds:
                break
            cycles += 1
            for idx, (frame, dt_ms) in enumerate(zip(frames, times)):
                if elapsed >= self.max_seconds:
                    break
                self.board.send_frame(frame, dt_ms)
                sent_frames.append([float(v) for v in frame])
                sent_times.append(float(dt_ms))
                elapsed += dt_ms / 1000.0

                # 低频采样 (每 sample_every 帧一次)
                if idx % self.sample_every == 0:
                    imu_samples.append(self.board.read_imu())
                    # 舵机位置回读: 阻塞且慢, 只在采样点读少数几个
                    for sid in self.sample_servos:
                        self.board.read_position(sid)
                    # 摔倒判定: 用最近几个 IMU 样本
                    if self._imu_says_fall(imu_samples):
                        aborted_by_fall = True
                        break
            if aborted_by_fall:
                break

        # 3) 估出这一趟的 outcome
        outcome = self.estimator.estimate(sent_frames, sent_times, imu_samples)

        # 4) 组装结果 + 过门槛 + 算 reward
        res = RunResult(
            concept=concept,
            frames=frames,
            times=times,
            travel_cm=float(outcome.get("travel_cm", 0.0)),
            lateral_cm=float(outcome.get("lateral_cm", 0.0)),
            yaw_rate_deg_s=float(outcome.get("yaw_rate_deg_s", 0.0)),
            wobble=float(outcome.get("wobble", 0.0)),
            fall_kind=str(outcome.get("fall_kind", "none")),
            duration_s=float(outcome.get("duration_s", elapsed)),
            frames_sent=len(sent_frames),
            diagnostics={
                "action_id": action_id,
                "base_action": self.base_action,
                "aborted_by_fall": aborted_by_fall,
                "cycles": cycles,
                "elapsed_commanded_s": elapsed,
                "sample_every": self.sample_every,
                "imu_samples": len(imu_samples),
                **{f"gait_{k}": v for k, v in
                   (outcome.get("gait") or {}).items()},
                **{f"out_{k}": v for k, v in outcome.items()
                   if k not in ("gait",)},
            },
        )
        # 门槛与奖励 (同一套代码, 真机/模拟器通用)
        compute_reward(res, self.min_travel_cm)
        self.runs.append(res)
        return res

    # 偏离竖直到这个角度以上判摔倒 (度)。水平站立 readings 接近 0, 不是摔倒。
    FALL_TILT_DEG = 45.0

    @classmethod
    def _imu_says_fall(cls, imu_samples: List[Tuple[float, float, float]],
                       need: int = 3) -> Optional[str]:
        """连续 need 个样本都判定同一姿态 -> 认为真倒了 (和 Fall_and_Stand 的
        count>=5 同思路: 单样本抖动不认账)。返回 fall_kind 或 None。

        姿态判据 (和官方 Fall_and_Stand.py 那个 abs(angle)<10 判"前倒"不同):
            官方把 atan2(ax, az) 接近 0 判成前倒并执行 stand_up_front。
            但水平站立时加速度计读的就是 (0, ·, +g), atan2(ax, az) == 0 ——
            照抄那一条的话机器人站着不动也会被判成"前倒"。
            这里改成: **偏离竖直到 FALL_TILT_DEG 以上才算倒**, 水平是正常态。
            (官方那条是 ihr 轴向约定不同还是真 bug, 上真机之前必须先验证,
             见台账 V1.03 附节。)
        """
        if len(imu_samples) < need:
            return None
        kinds = []
        for ax, ay, az in imu_samples[-need:]:
            if az == 0:
                kinds.append(None)
                continue
            pitch = math.degrees(math.atan2(ax, az))   # 0 = 竖直
            roll = math.degrees(math.atan2(ay, az))
            if abs(pitch) >= abs(roll):
                if abs(pitch) < cls.FALL_TILT_DEG:
                    kinds.append(None)                 # 水平站着
                else:
                    kinds.append("front" if ax < 0 else "back")
            else:
                kinds.append("side" if abs(roll) >= cls.FALL_TILT_DEG else None)
        if all(k is not None and k == kinds[0] for k in kinds):
            return str(kinds[0])
        return None

    # ------------------------------------------------------------------
    def run_many(self, concepts: Sequence[Sequence[float]],
                 skip_invalid: bool = True) -> List[RunResult]:
        """批量跑。skip_invalid=True 时越界候选跳过 (不让一个坏点炸掉整轮)。"""
        out: List[RunResult] = []
        for i, c in enumerate(concepts):
            try:
                out.append(self.run(c, action_id=f"cand_{i:03d}"))
            except ConceptOutOfBounds:
                if not skip_invalid:
                    raise
                continue
        return out

    def usable_results(self) -> List[RunResult]:
        """只回过门槛的 —— 这些才是能进 GP 训练集的。"""
        return [r for r in self.runs if r.gate_passed and r.reward is not None]

    # ------------------------------------------------------------------
    def walkability(self) -> Dict:
        """这个基准动作组 "能不能被改直" —— 跑了才知道会不会白干。

        髋屈伸不对称是走偏的主因。变换里 bias_correction 以
        `右髋 += 2*bias, 左髋 -= 2*bias` 的形式补偿, 即净不对称移动 4*bias。

        V1.03 起 bounds 改为**相对基准动作** (core/encoder.py 的
        bias_correction_bounds), 所以"可达性"不再是一个 yes/no 问题 ——
        永远可达。真正该看的是**余量**: 如果改直所需的 bias 几乎吃掉整个
        区间, 说明这个动作组本身歪得厉害, 优化器大部分预算会花在校直上,
        没有余量去优化步幅/稳定。这时该考虑换基准动作组。
        """
        names = list(CONCEPT_DIMENSIONS)
        i_bias = names.index("bias_correction")
        lo, hi = self.bounds["bias_correction"]
        base_asym = float(self.base_gait.get("hip_asymmetry", 0.0))

        need = -base_asym / 4.0
        radius = max(abs(lo), abs(hi))
        # 余量: 改直之后还能往任一侧再掰多少
        headroom = radius - abs(need)

        concept = np.zeros(len(names))
        concept[i_bias] = need
        frames, _ = self.decoder.decode(concept)
        residual = observe_gait(frames, []).net_asym

        return {
            "base_action": self.base_action,
            "base_hip_asymmetry": round(base_asym, 3),
            "bias_needed_for_straight": round(need, 3),
            "bias_bounds": [lo, hi],
            "bias_reachable": lo <= need <= hi,
            "straightening_headroom": round(float(headroom), 3),
            "residual_net_asym_pulse": round(float(residual), 3),
            "verdict": self._walkability_verdict(base_asym, need, headroom),
        }

    @staticmethod
    def _walkability_verdict(base_asym: float, need: float, headroom: float) -> str:
        if abs(base_asym) < 1e-6:
            return "ok: 基准动作本身髋对称, bias 全区间都可用于主动转向"
        if headroom >= BIAS_CORRECTION_SLACK * 0.5:
            return ("ok: 可改直, 且改直后仍有 "
                    f"{headroom:.1f} 单位余量")
        return ("勉强: 可改直但余量只剩 "
                f"{headroom:.1f} 单位 —— 优化器大部分预算会花在校直上, "
                "建议换一个 hip_asymmetry 更小的基准动作组")
