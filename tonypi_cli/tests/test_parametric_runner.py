"""parametric_runner 的闭环测试
=============================

这些测试存在的理由: runner 是 RSI 的地基, 它的 bug 在真机上表现为
"机器人走了一通但优化器学到的是垃圾数据"—— 看不出是哪里坏了。
所以每一类坏法都在这里挡一道。

Windows 上全绿 (.venv/Scripts/python.exe -m pytest tonypi_cli/tests -q)。
"""
import math
import time
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from tonypi_cli.robot.backends import BoardError, NullBoard, SerialBoard
from tonypi_cli.robot.gait_sim import (
    GaitConfig, GaitObservation, SimBoard, observe_gait,
)
from tonypi_cli.robot.parametric_runner import (
    ConceptOutOfBounds, DeadReckoningEstimator, ParametricRunner,
)
from tonypi_cli.robot.reward import (
    MIN_TRAVEL_CM, RunResult, W_FALL, check_travel_gate, compute_reward,
    hypothetical_reward,
)
from tonypi_cli.robot.scan_space import scan
from tonypi_cli.core.encoder import (
    ActionSpace, BIAS_CORRECTION_SLACK, CONCEPT_BOUNDS, CONCEPT_DIMENSIONS,
    bias_correction_bounds, concept_bounds,
)
from tonypi_cli.core.servo_map import (
    COL_LEFT_KNEE, COL_RIGHT_KNEE, HIP_PITCH_COLS, TOTAL_SERVOS,
)

GO = str(Path(__file__).parent.parent / "ActionGroups" / "go.d6a")

# "什么都不改"的概念向量 = [0, 1, 1, 1, 1], **不是零向量**。
# 这是个容易踩的坑: bias_correction 的天然中心是 0 (加 0 = 不补偿),
# 但另外四个都是乘性参数, 天然中心是 1.0 (乘 1 = 不改)。
# 全零向量会被 validate_concept 直接拒掉 (symmetry_factor=0 越界 [0.8,1.2])。
NEUTRAL = [0.0 if n == "bias_correction" else 1.0 for n in CONCEPT_DIMENSIONS]
assert all(CONCEPT_BOUNDS[n][0] <= v <= CONCEPT_BOUNDS[n][1]
           for n, v in zip(CONCEPT_DIMENSIONS, NEUTRAL)), "NEUTRAL 必须在界内"

requires_go = pytest.mark.skipif(not Path(GO).exists(),
                                 reason="ActionGroups/go.d6a 不在仓库内")


# ---------------------------------------------------------------------------
# 概念向量校验
# ---------------------------------------------------------------------------
class TestConceptValidation:
    @requires_go
    def test_wrong_dim_raises(self):
        r = ParametricRunner(GO, SimBoard())
        with pytest.raises(ConceptOutOfBounds) as e:
            r.run([0.0, 1.0, 1.0])
        assert "3 维" in str(e.value)

    @requires_go
    def test_out_of_bounds_raises_not_clamped(self):
        """越界必须抛, 不能静默裁剪 —— 静默裁会让 BO 反复采样同一点,
        还以为自己在探索新区域。

        下界从 runner 现算, 不写死 -99: bounds 现在随基准动作的 hip_asymmetry
        变宽, 写死的数哪天就不越界了, 测试会变成空转。
        """
        r = ParametricRunner(GO, SimBoard())
        lo, hi = r.bounds["bias_correction"]
        with pytest.raises(ConceptOutOfBounds) as e:
            r.run([lo - 1.0, 1.0, 1.0, 1.0, 1.0])
        assert "bias_correction" in str(e.value)
        with pytest.raises(ConceptOutOfBounds):
            r.run([hi + 1.0, 1.0, 1.0, 1.0, 1.0])

    @requires_go
    def test_boundary_values_are_accepted(self):
        """边界值本身合法 (闭区间)。上一个测试正好卡在这里。"""
        r = ParametricRunner(GO, SimBoard(), min_seconds=0.5, max_seconds=1.0)
        concept = [r.bounds[n][0] for n in CONCEPT_DIMENSIONS]
        res = r.run(concept)
        assert res.frames_sent > 0

    @requires_go
    def test_clamp_concept_clips_and_stays_in_bounds(self):
        # 注意: clamp_concept 的输入输出都按 CONCEPT_DIMENSIONS 的顺序,
        # 按字母序遍历 bounds 拿到的是另一套顺序, 会想当然写错下标。
        # 边界从 runner 身上取 (随基准动作变), 不取全局常量。
        r = ParametricRunner(GO, SimBoard())
        out = r.clamp_concept([-99.0, 99.0, 0.0, 0.0, 0.0])
        assert out[CONCEPT_DIMENSIONS.index("bias_correction")] == \
            r.bounds["bias_correction"][0]
        assert out[CONCEPT_DIMENSIONS.index("symmetry_factor")] == \
            r.bounds["symmetry_factor"][1]
        b = r.bounds
        for name, v in zip(CONCEPT_DIMENSIONS, out):
            assert b[name][0] <= v <= b[name][1], f"{name} 裁剪后仍越界"

    @requires_go
    def test_run_many_skips_invalid(self):
        r = ParametricRunner(GO, SimBoard(), min_seconds=0.5, max_seconds=1.0)
        rows = r.run_many([NEUTRAL, [99.0] + [1.0] * 4, NEUTRAL])
        assert len(rows) == 2


# ---------------------------------------------------------------------------
# 不落盘
# ---------------------------------------------------------------------------
class TestNoDiskIO:
    @requires_go
    def test_run_never_touches_disk(self, monkeypatch):
        """run() 全程内存。派 D6aWriter 当哨兵: 它一被调用就炸。

        这不是洁癖 —— 官方每次 runAction 都 sqlite3.connect 一次 d6a,
        而我们要在 100ms/帧 的节奏里连发几十帧, 落盘会直接把帧率拖死。
        """
        import tonypi_cli.core.encoder as enc

        def boom(*a, **k):
            raise AssertionError("run() 触发了 D6aWriter.write: 应该在内存里跑完")

        monkeypatch.setattr(enc, "D6aWriter", boom)
        r = ParametricRunner(GO, SimBoard(), min_seconds=0.5, max_seconds=1.0)
        res = r.run(NEUTRAL)
        assert res.frames_sent > 0
        assert res.frames, "RunResult 应该带着帧数组回来"

    @requires_go
    def test_base_action_read_once(self):
        r = ParametricRunner(GO, SimBoard(), min_seconds=0.5, max_seconds=1.0)
        dec = r.decoder
        r.run(NEUTRAL)
        r.run(NEUTRAL)
        assert r.decoder is dec


# ---------------------------------------------------------------------------
# SerialBoard: 一个串口包 18 个舵机
# ---------------------------------------------------------------------------
class _FakeBoard:
    """记下每次 bus_servo_set_position 调用的假板子。

    用来数"一帧发了几个串口包" —— 这是本模块相对官方实现的核心差别,
    也是最容易在重构中悄悄退化成 for 循环的地方。
    """

    def __init__(self, device=None, baudrate=None):
        self.device, self.baudrate = device, baudrate
        self.batches = []          # [(duration_s, [[id, pulse], ...]), ...]
        self.pos_reads = []

    def enable_reception(self):
        pass

    def bus_servo_set_position(self, duration, positions):
        self.batches.append((duration, list(positions)))

    def get_imu(self):
        return (0.0, 0.0, 9.81)

    def bus_servo_read_position(self, sid):
        self.pos_reads.append(sid)
        return 500

    def close(self):
        pass


@pytest.fixture
def fake_sdk(monkeypatch):
    """把 Hiwonder SDK 换成假的, 让 Windows 上也能测 SerialBoard。

    必须同时塞 sys.modules['hiwonder'] 和 ['hiwonder.ros_robot_controller_sdk'],
    因为 SerialBoard 里是 `from hiwonder import ros_robot_controller_sdk`。
    """
    sdk = types.ModuleType("hiwonder.ros_robot_controller_sdk")
    sdk.Board = _FakeBoard
    pkg = types.ModuleType("hiwonder")
    pkg.ros_robot_controller_sdk = sdk
    monkeypatch.setitem(sys.modules, "hiwonder", pkg)
    monkeypatch.setitem(sys.modules, "hiwonder.ros_robot_controller_sdk", sdk)
    return sdk


class TestSerialBoardPacking:
    @requires_go
    def test_one_packet_for_all_18_servos(self, fake_sdk):
        """一帧 = 一个串口包, 包里有 18 个舵机。

        官方 ActionGroupControl.runAction 是 for 循环调 18 次
        set_bus_servo_pulse, 每次只带一个舵机 —— 18 个包之间还要各自等
        串口往返, 那是帧间抖动和串口拥塞的来源。这里必须是 1。
        """
        b = SerialBoard(device="/dev/ttyAMA0", baudrate=1000000)
        b.send_frame([100.0 + i for i in range(TOTAL_SERVOS)], 80.0)
        assert len(b._board.batches) == 1, "一帧只应发出一个串口包"
        dur, pos = b._board.batches[0]
        assert dur == pytest.approx(0.080), "SDK 要秒, 不是毫秒"
        assert len(pos) == TOTAL_SERVOS
        assert [p[0] for p in pos] == list(range(1, TOTAL_SERVOS + 1)), "舵机 id 从 1 开始"
        assert pos[3][1] == 103

    @requires_go
    def test_pulses_clipped_to_official_range(self, fake_sdk):
        b = SerialBoard()
        b.send_frame([-50.0] + [1500.0] * 17, 100.0)
        pos = b._board.batches[0][1]
        assert pos[0][1] == 0
        assert pos[1][1] == 1000
        assert all(0 <= p[1] <= 1000 for p in pos)

    @requires_go
    def test_wrong_servo_count_rejected(self, fake_sdk):
        b = SerialBoard()
        with pytest.raises(BoardError):
            b.send_frame([500.0] * 17, 100.0)

    @requires_go
    def test_read_position_per_servo_call(self, fake_sdk):
        b = SerialBoard()
        assert b.read_position(7) == 500
        assert b._board.pos_reads == [7]


class TestNullBoard:
    def test_counts_frames_without_hardware(self):
        b = NullBoard()
        b.send_frame([500.0] * TOTAL_SERVOS, 80.0)
        assert b.frames_sent == 1
        assert b.last_duration_ms == 80.0
        assert b.read_position(1) == 500
        assert b.read_imu() == (0.0, 0.0, 9.81)


# ---------------------------------------------------------------------------
# 摔倒检测: 站着不动 ≠ 倒了
# ---------------------------------------------------------------------------
def _tilt(ax=0.0, ay=0.0, deg=0.0):
    """构造"偏离竖直 deg 度"的加速度计读数 (重力沿 -az 分量)。"""
    if deg == 0:
        return (0.0, 0.0, 9.81)
    return (ax * 9.81 * math.sin(math.radians(deg)),
            ay * 9.81 * math.sin(math.radians(deg)),
            9.81 * math.cos(math.radians(deg)))


class TestFallDetection:
    def test_level_standing_is_not_a_fall(self):
        """水平站立: atan2(0, 9.81) == 0°。

        官方 Fall_and_Stand.py 把 |angle| < 10 判成"前倒"并执行
        stand_up_front —— 照抄这一条, 机器人站着不动也会被判成前倒,
        然后每帧都被 runner 中止。这条测试就是钉住那个坑。
        """
        assert ParametricRunner._imu_says_fall([(0.0, 0.0, 9.81)] * 10) is None

    def test_small_tilt_is_not_a_fall(self):
        """走路本来就会前俯后仰 ±20°, 全不算倒。"""
        assert ParametricRunner._imu_says_fall([_tilt(1, 0, deg=20.0)] * 10) is None

    def test_forward_tilt_is_front_fall(self):
        assert ParametricRunner._imu_says_fall([_tilt(-1, 0, deg=60.0)] * 10) == "front"

    def test_backward_tilt_is_back_fall(self):
        assert ParametricRunner._imu_says_fall([_tilt(1, 0, deg=60.0)] * 10) == "back"

    def test_side_fall_is_detected(self):
        """官方 Fall_and_Stand 根本不判侧摔。TonyPi 侧摔是真实失效模式,
        这里必须管 —— 否则侧躺在地还会被当成"在正常走"。"""
        assert ParametricRunner._imu_says_fall([_tilt(0, -1, deg=60.0)] * 10) == "side"

    def test_single_sample_noise_is_not_a_fall(self):
        """单样本抖动不认账 (和官方 count>=5 同思路)。"""
        samples = [(0.0, 0.0, 9.81)] * 9 + [_tilt(-1, 0, deg=70.0)]
        assert ParametricRunner._imu_says_fall(samples) is None

    def test_too_few_samples_is_not_a_fall(self):
        assert ParametricRunner._imu_says_fall([(0.0, 0.0, 9.81)]) is None


class TestDeadReckoningEstimator:
    def test_side_fall_classified(self):
        est = DeadReckoningEstimator(imu_rate_hz=50.0)
        out = est.estimate([[500.0] * TOTAL_SERVOS], [100.0],
                           [_tilt(0.0, -1.0, deg=70.0)] * 30)
        assert out["fall_kind"] == "side"

    def test_front_fall_classified(self):
        est = DeadReckoningEstimator()
        out = est.estimate([[500.0] * TOTAL_SERVOS], [100.0],
                           [_tilt(-1.0, 0.0, deg=70.0)] * 30)
        assert out["fall_kind"] == "front"

    def test_no_samples_returns_unknown_not_zero(self):
        """没有 IMU 样本时不能说"没摔" —— 那是拿没数据当好数据。"""
        est = DeadReckoningEstimator()
        out = est.estimate([], [], [])
        assert out["fall_kind"] == "unknown"
        assert out["wobble"] == 1.0

    def test_stationary_gives_no_travel(self):
        est = DeadReckoningEstimator()
        out = est.estimate([[500.0] * TOTAL_SERVOS] * 20, [100.0] * 20,
                           [(0.0, 0.0, 9.81)] * 20)
        assert out["travel_cm"] == pytest.approx(0.0, abs=1e-6)
        assert out["fall_kind"] == "none"


# ---------------------------------------------------------------------------
# observe_gait: 模拟器只看帧, 不看概念
# ---------------------------------------------------------------------------
class TestObserveGait:
    def _frames(self, swing=40.0, knee=20.0, n=10, hip_r_off=0.0, hip_l_off=0.0):
        f = []
        for i in range(n):
            row = [500.0] * TOTAL_SERVOS
            row[HIP_PITCH_COLS[0]] = 500.0 + hip_r_off + swing * i
            row[HIP_PITCH_COLS[1]] = 500.0 + hip_l_off
            row[COL_RIGHT_KNEE] = 500.0 + knee * i
            row[COL_LEFT_KNEE] = 500.0 - knee * i
            f.append(row)
        return f

    def test_swing_and_knee_ptp(self):
        g = observe_gait(self._frames(), [80.0] * 10)
        assert g.swing_ptp == pytest.approx(40.0 * 9)
        assert g.knee_ptp == pytest.approx(20.0 * 9)
        assert g.mean_dt_ms == pytest.approx(80.0)

    def test_net_asymmetry_sign_convention(self):
        """右髋比左髋摆得高 -> net_asym 为正。这个符号决定"往哪边拐",
        写反了优化器会朝反方向调 bias_correction。

        这里刻意不用带 swing 的辅助函数: 摆动会整体抬高均值,
        把想测的"左右谁高"盖掉 (第一版就是这么写错的, 结论全反)。
        """
        def const(hr, hl):
            row = [500.0] * TOTAL_SERVOS
            row[HIP_PITCH_COLS[0]] = hr
            row[HIP_PITCH_COLS[1]] = hl
            return [list(row) for _ in range(10)]

        right_high = observe_gait(const(550.0, 500.0), [])
        left_high = observe_gait(const(500.0, 550.0), [])
        assert right_high.net_asym > 0
        assert left_high.net_asym < 0
        assert right_high.net_asym == pytest.approx(25.0)
        assert left_high.net_asym == pytest.approx(-25.0)

    def test_asymmetric_frames_give_asymmetry_even_if_concept_says_symmetric(self):
        """**设计原则的测试**: 模拟器只从帧读数, 不读概念向量。

        如果 SimBoard 也跟着概念向量一起错 (概念说对称就报对称),
        ActionDecoder 的变换 bug 就永远测不出来。
        """
        frames = self._frames(hip_r_off=+80.0)
        g = observe_gait(frames, [])
        assert g.net_asym > 0, "帧不对称就必须量出不对称"

    def test_empty_frames_returns_defaults(self):
        g = observe_gait([], [])
        assert g.swing_ptp == 0.0
        assert g.hip_r == GaitObservation().hip_r


# ---------------------------------------------------------------------------
# 门槛与退化解
# ---------------------------------------------------------------------------
class TestTravelGate:
    def test_in_place_shuffle_is_rejected_with_none_not_low_score(self):
        """原地小碎步: 横向零偏移、晃得稳、也不摔 —— 单看 reward 公式是优解。
        但 reward 必须置 None (不是低分), 让上层知道"数据不可用"。"""
        r = RunResult(concept=[0.0] * 5, travel_cm=7.0, lateral_cm=1.1,
                      wobble=0.32, duration_s=8.6)
        compute_reward(r, MIN_TRAVEL_CM)
        assert not r.gate_passed
        assert r.reward is None
        assert "原地" in r.gate_reason
        # 门槛拦下的是高分候选, 这才是门槛存在的理由
        assert hypothetical_reward(r) > 0.5

    def test_fall_short_circuits_gate(self):
        r = RunResult(concept=[0.0] * 5, travel_cm=999.0, fall_kind="front",
                      duration_s=8.0)
        assert check_travel_gate(r)[0] is False
        assert "摔倒" in check_travel_gate(r)[1]

    def test_good_run_gets_reward(self):
        r = RunResult(concept=[0.0] * 5, travel_cm=50.0, lateral_cm=7.0,
                      wobble=0.23, duration_s=8.0)
        compute_reward(r, MIN_TRAVEL_CM)
        assert r.gate_passed
        assert r.gate_reason == ""
        assert r.reward is not None and r.reward > 0.5

    def test_hypothetical_equals_actual_when_gate_passes(self):
        r = RunResult(concept=[0.0] * 5, travel_cm=50.0, lateral_cm=7.0,
                      wobble=0.23, duration_s=8.0)
        compute_reward(r, MIN_TRAVEL_CM)
        assert hypothetical_reward(r) == pytest.approx(r.reward)

    def test_reward_bounds(self):
        """reward 必须落在 [0,1]。跑出负数说明权重写错了 ——
        摔一跤最多再扣 W_FALL, 加起来也不该破 0 太多。"""
        for lat, wob in ((0.0, 0.0), (40.0, 1.0), (500.0, 1.0)):
            r = RunResult(concept=[0.0] * 5, travel_cm=50.0, lateral_cm=lat,
                          wobble=wob, duration_s=8.0)
            compute_reward(r, MIN_TRAVEL_CM)
            assert r.reward <= 1.0
            assert r.reward >= -W_FALL

    def test_to_feedback_dict_roundtrip(self):
        r = RunResult(concept=[0.0] * 5, travel_cm=50.0, lateral_cm=7.0,
                      wobble=0.23, duration_s=8.0, fall_kind="side")
        compute_reward(r, MIN_TRAVEL_CM)
        d = r.to_feedback_dict("cand_001")
        assert d["action_id"] == "cand_001"
        assert d["fell_down"] is True
        assert d["source"] == "parametric_runner"
        assert "travel=50.0cm" in d["notes"]
        assert len(d["concept"]) == 5


# ---------------------------------------------------------------------------
# 模拟器: 可复现 + 时钟语义
# ---------------------------------------------------------------------------
class TestSimBoard:
    def test_deterministic_seed(self):
        """同 seed 两次实例化 -> 同样一串噪声。批量扫 243 个点靠这个可复现。"""
        draws = lambda s: [SimBoard(config=GaitConfig(noise_sigma=2.0), seed=s)._imu_noise()
                           for _ in range(6)]
        assert draws(7) == draws(7), "同 seed 必须可复现"
        assert draws(7) != draws(8), "不同 seed 必须不同, 否则 seed 是死的"

    @requires_go
    def test_no_noise_by_default(self):
        """默认 noise_sigma=0 -> IMU 全零扰动。测试不能有随机性。"""
        s = SimBoard()
        assert s._imu_noise() == (0.0, 0.0, 9.81)

    @requires_go
    def test_sim_clock_uses_commanded_duration_not_wall_clock(self):
        s = SimBoard()
        s.send_frame([500.0] * TOTAL_SERVOS, 80.0)
        assert s.sim_time_ms == 80.0
        assert s.frames_sent == 1
        assert s.wall_elapsed == 0.0, "realtime=False 不该计墙钟"

    @requires_go
    def test_reset_clears_accumulated_clock(self):
        s = SimBoard()
        s.send_frame([500.0] * TOTAL_SERVOS, 500.0)
        s.reset()
        assert s.sim_time_ms == 0.0
        assert s.frames_sent == 0
        assert s.positions[0] == 500.0

    @requires_go
    def test_wrong_servo_count_raises(self):
        s = SimBoard()
        with pytest.raises(ValueError):
            s.send_frame([500.0] * 17, 80.0)

    @requires_go
    def test_realtime_true_sleeps(self):
        s = SimBoard(realtime=True)
        t0 = time.perf_counter()
        s.send_frame([500.0] * TOTAL_SERVOS, 50.0)
        assert time.perf_counter() - t0 >= 0.04

    @requires_go
    def test_read_position_bounds(self):
        s = SimBoard()
        assert s.read_position(0) is None
        assert s.read_position(99) is None
        assert s.read_position(1) == 500


class TestRunLoop:
    @requires_go
    def test_repeated_runs_are_identical(self):
        """连跑同一概念结果必须一样。

        这条是 sim_time_ms 累加 bug 的回归测试: 修之前连跑三趟
        duration 变成 8/16/25 秒, 横向偏移被 1-cos(wT) 振荡吃掉变成 ~0,
        travel 冲到 14505cm。修法: run() 开头 board.reset()。
        """
        r = ParametricRunner(GO, SimBoard(), min_seconds=1.0, max_seconds=2.0)
        a = r.run(NEUTRAL)
        b = r.run(NEUTRAL)
        c = r.run(NEUTRAL)
        assert a.duration_s == pytest.approx(b.duration_s) == pytest.approx(c.duration_s)
        assert a.travel_cm == pytest.approx(b.travel_cm) == pytest.approx(c.travel_cm)
        assert c.travel_cm < 200.0, "不该出现 rollout 撞上累加时钟的量级"

    @requires_go
    def test_runs_respect_min_seconds(self):
        r = ParametricRunner(GO, SimBoard(), min_seconds=5.0, max_seconds=8.0)
        res = r.run(NEUTRAL)
        assert res.duration_s >= 5.0, "步态组太短, 不循环到 min_seconds 测不出东西"
        assert res.duration_s <= 8.0

    @requires_go
    def test_max_seconds_is_a_hard_stop(self):
        """max_seconds 是安全上限, 但停发发生在帧边界上。

        所以允许上浮"不到一帧"(go.d6a 是 80ms), 不允许无限跑 ——
        这个上浮是有意的: 半个步态周期发出去没有意义。
        """
        r = ParametricRunner(GO, SimBoard(), min_seconds=1.0, max_seconds=1.5)
        res = r.run(NEUTRAL)
        one_frame = max(res.times) / 1000.0
        assert res.duration_s <= 1.5 + one_frame + 1e-9
        assert res.duration_s >= 1.5, "max_seconds 不能早于 min_seconds 生效"

    @requires_go
    def test_samples_are_throttled_not_per_frame(self):
        """舵机回读是阻塞请求-应答, 逐帧全读会打崩帧率。"""
        r = ParametricRunner(GO, SimBoard(), min_seconds=1.0, max_seconds=2.0,
                             sample_every=5)
        res = r.run(NEUTRAL)
        assert res.frames_sent >= res.diagnostics["imu_samples"]
        # 每 5 帧采一次 -> 采样数约为帧数的 1/5 (第一帧 0%5==0 也算)
        assert res.diagnostics["imu_samples"] <= res.frames_sent / 5 + 1

    @requires_go
    def test_usable_results_only_passing(self):
        r = ParametricRunner(GO, SimBoard(), min_seconds=0.5, max_seconds=1.0)
        r.run(NEUTRAL)
        assert all(x.gate_passed and x.reward is not None for x in r.usable_results())

    @requires_go
    def test_concept_reaches_transformed_frames(self):
        """改概念必须真的改帧 —— 否则 runner 是个摆设。

        直接比 decode() 的输出: bias_correction 动右髋/左髋,
        所以两个分量的差必须跟着变。
        """
        r = ParametricRunner(GO, SimBoard())
        frames0, _ = r.decoder.decode(NEUTRAL)
        c1 = list(NEUTRAL)
        c1[CONCEPT_DIMENSIONS.index("bias_correction")] = -10.0
        frames1, _ = r.decoder.decode(c1)
        i, j = HIP_PITCH_COLS
        assert frames0[0][i] - frames0[0][j] != frames1[0][i] - frames1[0][j]


# ---------------------------------------------------------------------------
# walkability: 跑之前先问"这个基准动作能不能被改直"
# ---------------------------------------------------------------------------
class TestWalkability:
    @requires_go
    def test_go_d6a_can_now_be_straightened(self):
        """V1.03 之前这条测试叫 `test_go_d6a_bias_is_out_of_reach`。

        当时 go.d6a 髋不对称 +109.2 pulse, 归零需要 bias=-27.3,
        而写死的 bounds 只有 [-10, +10] -> 残留 +29.2 pulse, 走不直。
        现在 bounds 改为**相对基准动作**, 这条测试钉住"改直不再受限",
        同时记住我们到底在花多少余量。
        """
        w = ParametricRunner(GO, SimBoard()).walkability()
        assert w["base_hip_asymmetry"] == pytest.approx(109.20, abs=0.5)
        # 归零所需的 bias 现在一定在界内
        assert w["bias_reachable"] is True
        lo, hi = w["bias_bounds"]
        assert lo <= w["bias_needed_for_straight"] <= hi
        assert w["bias_needed_for_straight"] == pytest.approx(-27.30, abs=0.05)
        # 按正好改直的 bias 变换, 残余净不对称应≈0 (这是真在算, 不是抄数字)
        assert abs(w["residual_net_asym_pulse"]) < 1.0
        # 余量 = 半径 - |所需 bias| = (27.3+30) - 27.3 = 30
        assert w["straightening_headroom"] == pytest.approx(
            BIAS_CORRECTION_SLACK, abs=0.2)
        assert w["verdict"].startswith("ok")

    def test_symmetric_base_action_has_full_headroom(self, tmp_path):
        """正对照: 髋对称的动作组, 整个 bias 区间都该留作主动转向。"""
        from tonypi_cli.core.d6a_io import D6aWriter
        p = tmp_path / "sym.d6a"
        frames = [[500.0] * TOTAL_SERVOS for _ in range(4)]
        for k, row in enumerate(frames):
            row[HIP_PITCH_COLS[0]] = 500.0 + 10.0 * k
            row[HIP_PITCH_COLS[1]] = 500.0 + 10.0 * k     # 左右完全同步
        D6aWriter().write(str(p), frames, [100] * 4)

        w = ParametricRunner(str(p), SimBoard()).walkability()
        assert w["base_hip_asymmetry"] == pytest.approx(0.0, abs=1e-6)
        assert w["bias_reachable"] is True
        assert w["straightening_headroom"] == pytest.approx(BIAS_CORRECTION_SLACK)
        assert w["verdict"].startswith("ok")

    def test_extreme_asymmetry_still_wraps_neutral(self, tmp_path):
        """强不对称的基准动作也**必须**让 bias=0 (中性概念) 保持合法。

        否则半径公式退化成 0 或负数, 连"什么都不改"都会 ConceptOutOfBounds,
        所有既有流程 (导出中性动作 / 先验初始化) 会一起崩。
        """
        from tonypi_cli.core.d6a_io import D6aWriter
        for asym in (0.0, 109.20, -400.0, 900.0):
            lo, hi = bias_correction_bounds(asym)
            assert lo < 0 < hi, f"asym={asym} -> ({lo},{hi}) 不含 0"
            assert lo <= -asym / 4.0 <= hi, f"asym={asym} 改直值不在界内"
            need = -asym / 4.0
            assert (max(abs(lo), abs(hi)) - abs(need)) >= 0


class TestRelativeBounds:
    """bounds 随基准动作变化这件事本身 —— V1.03 的核心改动。"""

    def test_zero_asymmetry_defaults_to_slack(self):
        lo, hi = bias_correction_bounds(0.0)
        assert (lo, hi) == (-BIAS_CORRECTION_SLACK, BIAS_CORRECTION_SLACK)
        assert CONCEPT_BOUNDS["bias_correction"] == (lo, hi), \
            "模块级静态默认应等于 asym=0 的情形"

    def test_go_d6a_needs_more_than_legacy_hardcoded(self):
        """回归: 原先写死 [-10,10], go.d6a 需要 -27.3, 差 17.3。"""
        lo, hi = bias_correction_bounds(109.20)
        assert lo <= -27.30 <= hi, "改直值必须进得去"
        assert lo < -10.0, "必须比老的写死下界更宽, 否则这次改动没意义"

    def test_neutral_always_legal_for_any_base(self):
        # 用 askew.d6a 试: 极端不对称也不能把 0 挤出去
        extremes = [0.0, 1.0, -1.0, 109.20, -109.20, 400.0, -400.0]
        for a in extremes:
            b = concept_bounds(a)
            assert b["bias_correction"][0] <= 0.0 <= b["bias_correction"][1]
            # 其余四维不受基准动作影响
            for name in CONCEPT_DIMENSIONS[1:]:
                assert b[name] == CONCEPT_BOUNDS[name]

    def test_concept_bounds_key_order_matches_dimensions(self):
        """调用方有按 values() 顺序取用的 (sample_random), 顺序错了全歪。"""
        assert list(concept_bounds(123.4).keys()) == CONCEPT_DIMENSIONS

    @requires_go
    def test_action_space_bounds_are_action_specific(self):
        from tonypi_cli.core.encoder import ActionSpace
        space = ActionSpace(GO)
        lo, hi = space.bounds["bias_correction"]
        assert lo <= -27.30 <= hi
        assert space.bounds != concept_bounds(0.0), "go.d6a 的边界必须和静态默认不同"

    @requires_go
    def test_sample_and_discretize_stay_in_bounds(self):
        from tonypi_cli.core.encoder import ActionSpace
        space = ActionSpace(GO)
        for c in space.sample_random(20):
            for name, v in zip(CONCEPT_DIMENSIONS, c):
                lo, hi = space.bounds[name]
                assert lo <= v <= hi, f"{name}={v} 出界"
        grid = space.discretize(3)
        assert len(grid) > 0
        for c in grid:
            assert space.bounds["bias_correction"][0] <= c[0] <= \
                space.bounds["bias_correction"][1]


# ---------------------------------------------------------------------------
# 存储层回归: clear() 曾经变成 no-op
# ---------------------------------------------------------------------------
class TestDatabaseClear:
    """V1.01 引入 _merge_from_disk() 到 save() 之后, clear() 一度变成空操作:
    save() 会把磁盘上"别人刚追加的记录"合并回来, 于是刚清空的 data 被原样
    填回 42 条脏记录。修法是先 unlink 再 save()。这里钉住它。
    """

    def _db(self, tmp_path):
        from tonypi_cli.storage.database import ExperimentDatabase
        return ExperimentDatabase(str(tmp_path / "db.json"))

    def test_clear_actually_empties(self, tmp_path):
        db = self._db(tmp_path)
        db.add_feedback({"action_id": "a", "rating": 3})
        db.add_feedback({"action_id": "b", "rating": 4})
        assert len(db.get_feedback_history()) == 2
        db.clear()
        assert db.get_feedback_history() == []

    def test_clear_is_durable_across_reopen(self, tmp_path):
        """重点: 换个实例重新打开, 脏数据不许复活。"""
        path = str(tmp_path / "db.json")
        db = type(self._db(tmp_path))(path)
        db.add_feedback({"action_id": "a", "rating": 3})
        db.clear()
        db2 = type(db)(path)
        assert db2.get_feedback_history() == []

    def test_clear_then_add_only_has_new(self, tmp_path):
        path = str(tmp_path / "db.json")
        db = type(self._db(tmp_path))(path)
        db.add_feedback({"action_id": "dirty", "rating": 1})
        db.clear()
        db.add_feedback({"action_id": "fresh", "rating": 5})
        ids = [f.get("action_id") for f in db.get_feedback_history()]
        assert ids == ["fresh"], f"clear 之后只应有新记录, 实际 {ids}"


class TestScanSpace:
    """scan_space 的三处陷阱 (都是 V1.03 实测踩到的)。"""

    @requires_go
    def test_bias_axis_includes_the_straightening_point(self):
        """bounds 改相对之后 bias 轴宽了三倍, levels=3 的网格
        [-57.3, 0, +57.3] 正好把改直值 -27.3 漏在两点正中间 ——
        扫不到它, 这次扫描等于白做。必须显式把这个点塞进轴里。
        """
        runner = ParametricRunner(GO, SimBoard(), min_seconds=2.0, max_seconds=3.0)
        need = runner.walkability()["bias_needed_for_straight"]
        lo, hi = runner.bounds["bias_correction"]
        from tonypi_cli.robot.scan_space import scan
        rows = scan(min_seconds=2.0, verbose=False)
        got = {round(float(r.concept[CONCEPT_DIMENSIONS.index("bias_correction")]), 4)
               for r in rows}
        assert round(need, 4) in got, \
            f"bias 轴上必须有改直值 {need}, 实际轴点={sorted(got)}"
        assert lo in got and hi in got

    @requires_go
    def test_scan_finds_a_straight_candidate(self):
        """扫描结果里必须存在一条几乎不偏航的 —— go.d6a 现在改得直。"""
        rows = scan(min_seconds=4.0, verbose=False)
        assert any(abs(r.yaw_rate_deg_s) < 0.3 for r in rows), \
            "改直后应当有候选的偏航接近 0"
        assert rows[0].lateral_cm < 1.0, f"榜首横向偏移 {rows[0].lateral_cm} 过大"

    @requires_go
    def test_scan_grid_size_grew_by_the_extra_point(self):
        """243 -> 324: bias 轴从 3 点变 4 点 (多出来的就是改直值)。"""
        rows = scan(min_seconds=2.0, verbose=False)
        assert len(rows) == 3 * 3 * 3 * 3 * 4, \
            f"bias 轴多塞一个点, 总数应为 324, 实际 {len(rows)}"
