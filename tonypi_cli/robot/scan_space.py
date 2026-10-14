"""概念空间扫描 (Windows 上用 SimBoard 快速跑)。

用途: 部署到 Pi 之前, 先在开发机上把"整个 5 维空间长什么样"看清楚 ——
      哪些区域能走直线、哪些区域被门槛毙掉、奖励地形是不是有坑。
      243 个角点约 2 秒 (realtime=False)。

跑法:  .venv/Scripts/python.exe -m tonypi_cli.robot.scan_space
"""
from __future__ import annotations

import itertools
import sys
from typing import List, Optional

from .parametric_runner import ParametricRunner
from .gait_sim import SimBoard, GaitConfig
from .reward import hypothetical_reward
from ..core.encoder import CONCEPT_DIMENSIONS


def scan(base_action: str = "tonypi_cli/ActionGroups/go.d6a",
         levels: int = 3,
         config: Optional[GaitConfig] = None,
         min_seconds: float = 8.0,
         verbose: bool = True) -> List:
    """扫 5^levels...  (每维 levels 个取值) 个角点, 按 reward 排序返回。"""
    runner = ParametricRunner(base_action, SimBoard(config=config),
                              min_seconds=min_seconds,
                              max_seconds=min_seconds + 2.0)
    w = runner.walkability()
    # 轴来自**这个基准动作**的边界: bias 维随 hip_asymmetry 变,
    # 用全局 CONCEPT_BOUNDS 会扫出一个根本不存在的空间。
    axes = []
    for name in CONCEPT_DIMENSIONS:
        lo, hi = runner.bounds[name]
        pts = [lo] if lo == hi else \
            [lo + (hi - lo) * i / (levels - 1) for i in range(levels)]
        # bias 轴特殊处理: bounds 改相对之后它宽了三倍 (go.d6a 是 ±57.3),
        # levels=3 的网格只取 [-57.3, 0, +57.3] —— **正好把"改直值"
        # -27.3 漏在两点正中间**。而那是唯一能让它走直线的 bias,
        # 扫不到就等于这次扫描白做。所以显式把这个点塞进轴里。
        if name == "bias_correction":
            need = float(w["bias_needed_for_straight"])
            if lo < need < hi and not any(abs(p - need) < 1e-9 for p in pts):
                pts.append(need)
        axes.append(pts)
    if verbose:
        print(f"基准: {base_action}")
        print(f"  髋不对称 {w['base_hip_asymmetry']:+.2f} pulse, "
              f"走直线需要 bias={w['bias_needed_for_straight']:+.2f}, "
              f"bounds={[round(v, 1) for v in w['bias_bounds']]} "
              f"-> 可达={w['bias_reachable']}, "
              f"改直后余量 {w['straightening_headroom']:+.2f}")
        print(f"  残余净不对称(bias 取到正好改直): "
              f"{w['residual_net_asym_pulse']:+.2f} pulse")
        print(f"  {w['verdict']}")
        print()

    rows = []
    total = 1
    for a in axes:
        total *= len(a)
    for i, concept in enumerate(itertools.product(*axes)):
        res = runner.run([float(v) for v in concept], action_id=f"s{i:04d}")
        rows.append(res)
        if verbose and (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{total}", file=sys.stderr)

    def key(r):
        # reward=None (被门槛毙掉) 必须是"最后", 不能是最前 ——
        # 写成 -1e9 会让无用候选占住榜单前几名。正数排到末尾。
        return 1e9 if r.reward is None else -r.reward
    rows.sort(key=key)
    return rows


def main() -> int:
    rows = scan()
    print(f"\n=== reward 前 8 ===")
    print(f"{'reward':>8}{'travel_cm':>11}{'lateral_cm':>12}{'yaw_d/s':>9}"
          f"{'wobble':>8}  {'fall':<6} concept")
    for r in rows[:8]:
        print(f"{r.reward:>8.3f}{r.travel_cm:>11.1f}{r.lateral_cm:>+12.1f}"
              f"{r.yaw_rate_deg_s:>+9.2f}{r.wobble:>8.3f}  {r.fall_kind:<6} "
              f"{[round(float(v), 2) for v in r.concept]}")

    gated = [r for r in rows if not r.gate_passed]
    print(f"\n=== 被位移门槛毙掉 {len(gated)}/{len(rows)} ===")
    for r in gated[:8]:
        print(f"{'None':>8}{r.travel_cm:>11.1f}{r.lateral_cm:>+12.1f}"
              f"{r.yaw_rate_deg_s:>+9.2f}{r.wobble:>8.3f}  {r.fall_kind:<6} "
              f"{[round(float(v), 2) for v in r.concept]}")

    print("\n=== 退化解演示: 只看 reward 公式会被骗, 加了门槛才安全 ===")
    if not gated:
        print("  (本次没有候选被毙掉 —— 门槛没有发挥作用的余地, "
              "不代表门槛没用; 见 tests/test_parametric_runner.py "
              "里显式构造的退化解用例)")
        return 0
    # 按"假如没有门槛能拿多少分"挑出一条来展示: 挑公式分最高的,
    # 那才是门槛真正拦下来的东西。
    worst = max(gated, key=hypothetical_reward)
    print(f"  门槛毙掉的候选 concept={[round(v, 2) for v in worst.concept]}")
    print(f"    travel={worst.travel_cm:.2f}cm  晃动={worst.wobble:.3f}  "
          f"摔={worst.fall_kind}")
    print(f"    若无门槛, 公式会给它 {hypothetical_reward(worst):.3f} 分 "
          f"(过门槛的最高分只有 {rows[0].reward:.3f})")
    print(f"    -> 它直行度满分、晃得比谁都稳, 单看 reward 公式是个优解; "
          f"但它 {worst.duration_s:.1f}s 只走了 {worst.travel_cm:.1f}cm.")
    print(f"    门槛判语: {worst.gate_reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
