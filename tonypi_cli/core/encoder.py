"""
动作编解码: 概念空间 (5 维) <-> d6a
===================================

概念空间（贝叶斯优化的旋钮）:
  [0] bias_correction   (相对基准动作, 见 bias_correction_bounds)
                       左右髋屈伸反向偏置  -> 修正"走路偏左/偏右"
  [1] symmetry_factor   (0.8 .. 1.2)   双腿摆幅对称缩放    -> 修正左右步态不对称
  [2] step_amplitude    (0.9 .. 1.1)   腿部摆动幅度缩放    -> 步幅大小
  [3] stability_margin  (0.95 .. 1.05) 腿部动作向中位收缩  -> 越大越保守越稳
  [4] time_scale        (0.8 .. 1.2)   全部帧时间缩放      -> 新旧舵机响应差异

⚠ bias_correction 不是全局常量: decode() 里它让净髋不对称移动 4*bias,
  所以能改直的范围取决于**基准动作自身的不对称度**。写死一个区间会导致
  某些动作组根本改不直 (详见 bias_correction_bounds 的说明)。

设计原则:
  - 只改腿 (ID 1-4 / 9-12) 和时间; 手臂与手爪保持动作库原样
  - 所有 deviation 都相对"基准动作中该列的均值"计算, 可组合叠加
  - 舵机值 clip 到 0-1000 (官方实际值域), 时间下限 TIME_MIN_MS
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json

from .d6a_io import D6aReader, D6aWriter
from .servo_map import (
    SERVO_NAMES, TOTAL_SERVOS, SERVO_MIN, SERVO_MAX, TIME_MIN_MS,
    LEG_RIGHT_COLS, LEG_LEFT_COLS, LEG_SWING_COLS, HIP_PITCH_COLS,
    UNTOUCHED_COLS,
)

CONCEPT_DIMENSIONS = [
    'bias_correction', 'symmetry_factor', 'step_amplitude',
    'stability_margin', 'time_scale',
]

# bias_correction 在"能改直基准动作"之外, 额外留多少余量 (单位: bias)。
# 30 是为了: ① 标定/地面不完全水平时能过校正 ② 能故意走出弧线。
BIAS_CORRECTION_SLACK = 30.0

# 除 bias_correction 外的静态边界 (与基准动作无关)
_MULTIPLICATIVE_BOUNDS: Dict[str, Tuple[float, float]] = {
    'symmetry_factor': (0.8, 1.2),
    'step_amplitude': (0.9, 1.1),
    'stability_margin': (0.95, 1.05),
    'time_scale': (0.8, 1.2),
}


def bias_correction_bounds(base_hip_asymmetry: float) -> Tuple[float, float]:
    """能把这个基准动作改直所需要的 bias_correction 取值范围。

    为什么必须是相对的 —— V1.03 实测:
        go.d6a 的 hip_asymmetry = +109.20 pulse。decode() 里 bias 干的事是
        `右髋 += 2*bias, 左髋 -= 2*bias`, 即净不对称移动 **4*bias**,
        所以归零需要 bias = -109.20/4 = **-27.30**。
        而原先写死的 [-10, +10] 最多只够 -10 -> 残留 +29.2 pulse,
        优化器顶在边界上仍然走不直。扫描 243 个角点, reward 前 8 名
        全部贴在 bias=-10 那面墙上 —— 那是搜索空间的问题, 不是优化器不行。

    取法: 半径 = |改直所需 bias| + BIAS_CORRECTION_SLACK, 且不小于 SLACK。
    `max(SLACK, ...)` 那一项保证半径永不为 0, 于是 **0 永远在界内** ——
    中性概念 [0,1,1,1,1] 对任何动作组都合法, 否则一个强不对称的基准动作
    会让"什么都不改"变成越界输入。

    代价 (接受): 区间对 0 是对称的, 所以对 go.d6a 而言上方多出了
    "往反方向掰"的余量 (-57.3, +57.3)。优化器不会主动去那儿, 真去了
    也只是学到"那边更歪", 无害。
    """
    need = -float(base_hip_asymmetry) / 4.0
    radius = max(BIAS_CORRECTION_SLACK, abs(need) + BIAS_CORRECTION_SLACK)
    return (-radius, radius)


def concept_bounds(base_hip_asymmetry: float = 0.0) -> Dict[str, Tuple[float, float]]:
    """完整的概念边界。base_hip_asymmetry=0 时即"无基准动作"的静态默认值。"""
    out: Dict[str, Tuple[float, float]] = {
        'bias_correction': bias_correction_bounds(base_hip_asymmetry),
    }
    out.update(_MULTIPLICATIVE_BOUNDS)
    # 保持 CONCEPT_DIMENSIONS 的顺序 (调用方有按 values() 顺序取用的)
    return {name: out[name] for name in CONCEPT_DIMENSIONS}


# 静态默认边界 (基准动作 hip_asymmetry = 0)。
# 只在没有基准动作时用 —— 有基准动作就该用 concept_bounds(asym)。
# 保留这个模块常量是因为多处 `from ..core.encoder import CONCEPT_BOUNDS`。
CONCEPT_BOUNDS: Dict[str, Tuple[float, float]] = concept_bounds(0.0)


class ActionEncoder:
    """d6a -> 概念向量 (近似反推, 用于扫描/展示; 优化循环直传生成时的概念值)"""

    CONCEPT_DIMENSIONS = CONCEPT_DIMENSIONS

    def __init__(self, base_action_path: Optional[str] = None):
        self.base_frames = None
        self.base_times = None
        self.base_statistics = None
        self.base_hip_asymmetry = 0.0     # 没有基准动作时按"已对称"处理
        if base_action_path:
            self.load_base(base_action_path)

    def load_base(self, d6a_path: str):
        reader = D6aReader(d6a_path)
        data = reader.read()
        self.base_frames = data['frames']
        self.base_times = data.get('times')
        self.base_statistics = reader.get_statistics()
        self.base_hip_asymmetry = float(
            (self.base_statistics or {}).get('hip_asymmetry', 0.0) or 0.0)

    @property
    def bounds(self) -> Dict[str, Tuple[float, float]]:
        """本编码器所绑定基准动作的概念边界 (bias 维随 hip_asymmetry 变)。"""
        return concept_bounds(self.base_hip_asymmetry)

    @property
    def bias_bounds(self) -> Tuple[float, float]:
        return bias_correction_bounds(self.base_hip_asymmetry)

    def encode(self, d6a_path: str) -> np.ndarray:
        if self.base_frames is None:
            raise ValueError("No base action loaded. Call load_base() first.")
        reader = D6aReader(d6a_path)
        data = reader.read()
        return self.encode_from_frames(data['frames'], data.get('times'))

    def encode_from_frames(self, frames: List[List[int]],
                           times: Optional[List[int]] = None) -> np.ndarray:
        if self.base_frames is None:
            raise ValueError("No base action loaded. Call load_base() first.")

        arr = np.array(frames, dtype=float)
        base = np.array(self.base_frames, dtype=float)

        # bias: 左右髋屈伸均值差的相对变化
        cur_diff = float(np.mean(arr[:, HIP_PITCH_COLS[0]]) - np.mean(arr[:, HIP_PITCH_COLS[1]]))
        base_diff = float(np.mean(base[:, HIP_PITCH_COLS[0]]) - np.mean(base[:, HIP_PITCH_COLS[1]]))
        bias = np.clip((cur_diff - base_diff) / 4.0, *self.bias_bounds)

        # symmetry: 右腿摆幅 / 左腿摆幅 (相对基准比值)
        def swing_std(a):
            cols = LEG_SWING_COLS
            return float(np.mean([np.std(a[:, c]) for c in cols])) + 1e-6
        sym = swing_std(arr) / swing_std(base)
        # 若左右方向性变化, 用左右腿 std 比修正符号感知
        r_std = float(np.std(arr[:, LEG_RIGHT_COLS[1]])) + 1e-6
        l_std = float(np.std(arr[:, LEG_LEFT_COLS[1]])) + 1e-6
        lr = r_std / l_std
        sym = np.clip(1.0 + (sym - 1.0) * 0.5 + (lr - 1.0) * 0.5,
                      *CONCEPT_BOUNDS['symmetry_factor'])

        # amplitude: 腿部摆动幅度比
        def swing_ptp(a):
            return float(np.mean([np.ptp(a[:, c]) for c in LEG_SWING_COLS])) + 1e-6
        amp = np.clip(swing_ptp(arr) / swing_ptp(base), *CONCEPT_BOUNDS['step_amplitude'])

        # stability: 腿部总 deviation 比 (收缩 => >1)
        def leg_dev(a):
            leg = np.concatenate([a[:, LEG_RIGHT_COLS], a[:, LEG_LEFT_COLS]], axis=1)
            centers = np.mean(base[:, LEG_RIGHT_COLS + LEG_LEFT_COLS], axis=0)
            return float(np.mean(np.abs(leg - centers))) + 1e-6
        dev_ratio = leg_dev(base) / leg_dev(arr)  # 变小 => 比值>1 => 更稳
        stab = np.clip(dev_ratio, *CONCEPT_BOUNDS['stability_margin'])

        # time_scale: 平均帧时间比
        ts = 1.0
        if times and self.base_times:
            cur_t = float(np.mean(times))
            base_t = float(np.mean(self.base_times))
            if base_t > 0:
                ts = np.clip(cur_t / base_t, *CONCEPT_BOUNDS['time_scale'])

        return np.array([bias, sym, amp, stab, ts], dtype=float)

    def concept_to_dict(self, concept: np.ndarray) -> Dict[str, float]:
        return {name: float(concept[i]) for i, name in enumerate(CONCEPT_DIMENSIONS)}

    def dict_to_concept(self, concept_dict: Dict[str, float]) -> np.ndarray:
        defaults = {'bias_correction': 0.0, 'symmetry_factor': 1.0, 'step_amplitude': 1.0,
                    'stability_margin': 1.0, 'time_scale': 1.0}
        return np.array([concept_dict.get(k, defaults[k]) for k in CONCEPT_DIMENSIONS])


class ActionDecoder:
    """概念空间 -> d6a 帧"""

    def __init__(self, base_action_path: str):
        reader = D6aReader(base_action_path)
        data = reader.read()
        self.base_frames = data['frames']
        self.base_times = data.get('times') or []
        self.base_statistics = reader.get_statistics()
        self.encoder = ActionEncoder(base_action_path)
        self._base_arr = np.array(self.base_frames, dtype=float)
        # 每列中心 = 基准均值 (摆动缩放的锚点)
        self._col_centers = np.mean(self._base_arr, axis=0) if len(self._base_arr) else None

    @property
    def bounds(self) -> Dict[str, Tuple[float, float]]:
        """随基准动作 hip_asymmetry 变化的概念边界。"""
        return self.encoder.bounds

    def decode(self, concept_vector) -> Tuple[List[List[int]], List[int]]:
        """概念向量 -> (frames, times)"""
        concept = np.asarray(concept_vector, dtype=float).ravel()
        bias = float(concept[0])
        sym = float(concept[1])
        amp = float(concept[2])
        stab = float(concept[3])
        ts = float(concept[4]) if len(concept) > 4 else 1.0

        # 各组缩放系数 (相对基准中心的 deviation 乘子)
        scale = np.ones(TOTAL_SERVOS, dtype=float)
        # 对称: 右腿 x sym, 左腿 x (2-sym)
        for c in LEG_RIGHT_COLS:
            scale[c] *= sym
        for c in LEG_LEFT_COLS:
            scale[c] *= (2.0 - sym)
        # 步幅: 腿部摆动列
        for c in LEG_SWING_COLS:
            scale[c] *= amp
        # 稳定: stability>1 => 收缩 (乘 2-stab), <1 => 放大
        for c in LEG_RIGHT_COLS + LEG_LEFT_COLS:
            scale[c] *= (2.0 - stab)

        frames: List[List[int]] = []
        for row in self._base_arr:
            dev = row - self._col_centers
            new_row = self._col_centers + dev * scale
            # bias: 左右髋屈伸反向偏置 (修正走偏; 符号由优化器学出)
            new_row[HIP_PITCH_COLS[0]] += 2.0 * bias
            new_row[HIP_PITCH_COLS[1]] -= 2.0 * bias
            # 手臂/手爪保持原样 (scale=1 且不加 bias, 已由 UNTOUCHED 保证)
            for c in UNTOUCHED_COLS:
                new_row[c] = row[c]
            frames.append([int(round(max(SERVO_MIN, min(SERVO_MAX, v)))) for v in new_row])

        # 时间缩放
        base_times = self.base_times or [100] * len(frames)
        times = [max(TIME_MIN_MS, int(round(t * ts))) for t in base_times[:len(frames)]]
        while len(times) < len(frames):
            times.append(max(TIME_MIN_MS, int(round(100 * ts))))

        return frames, times

    def decode_to_file(self, concept_vector, output_path: str, fmt: str = 'sqlite'):
        frames, times = self.decode(concept_vector)
        D6aWriter().write(output_path, frames, times, format=fmt)

    def get_concept_bounds(self) -> Dict[str, Tuple[float, float]]:
        """本基准动作的概念边界 (bias 维随 hip_asymmetry 走, 见 concept_bounds)"""
        return self.bounds


class ActionSpace:
    """动作空间管理 (优化器入口)"""

    def __init__(self, base_action_path: str):
        self.base_action_path = base_action_path
        self.decoder = ActionDecoder(base_action_path)
        self.encoder = self.decoder.encoder

    @property
    def bounds(self) -> Dict[str, Tuple[float, float]]:
        """本基准动作的概念边界 —— 不是全局常量, 换动作组 bias 维会变。"""
        return self.decoder.bounds

    @property
    def dim(self) -> int:
        return len(CONCEPT_DIMENSIONS)

    def concept_to_d6a(self, concept_vector, output_path: str, fmt: str = 'sqlite'):
        self.decoder.decode_to_file(concept_vector, output_path, fmt=fmt)

    def d6a_to_concept(self, d6a_path: str) -> np.ndarray:
        return self.encoder.encode(d6a_path)

    def neutral_concept(self) -> np.ndarray:
        return np.array([0.0, 1.0, 1.0, 1.0, 1.0])

    def sample_random(self, n: int = 1) -> np.ndarray:
        bounds = list(self.bounds.values())
        samples = np.array([
            [np.random.uniform(lo, hi) for lo, hi in bounds]
            for _ in range(n)
        ])
        return samples if n > 1 else samples[0]

    def discretize(self, resolution: int = 5) -> np.ndarray:
        """离散化概念空间 (5 维笛卡尔积)"""
        from itertools import product
        b = self.bounds
        bias_range = np.linspace(b['bias_correction'][0], b['bias_correction'][1], 9)
        sym_range = np.linspace(b['symmetry_factor'][0], b['symmetry_factor'][1], resolution)
        amp_range = np.linspace(b['step_amplitude'][0], b['step_amplitude'][1], resolution)
        stab_range = np.linspace(b['stability_margin'][0], b['stability_margin'][1], 3)
        time_range = np.linspace(b['time_scale'][0], b['time_scale'][1], resolution)
        points = list(product(bias_range, sym_range, amp_range, stab_range, time_range))
        return np.array(points)

    def concept_to_dict(self, concept) -> Dict[str, float]:
        return self.encoder.concept_to_dict(concept)

    def dict_to_concept(self, concept_dict: Dict[str, float]) -> np.ndarray:
        return self.encoder.dict_to_concept(concept_dict)
