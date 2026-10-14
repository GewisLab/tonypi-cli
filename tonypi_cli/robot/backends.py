"""机器人硬件抽象层 (parametric_runner 的地基)
=============================================

三个实现, 同一个接口:

  SerialBoard  —— 真机 (树莓派 / TonyPi)。懒加载 Hiwonder SDK,
                   因为 SDK 里有 serial, Windows 上根本 import 不进来。
                   关键点: 一次 send_frame 把 18 个舵机打成 *一个* 串口包,
                   而官方 ActionGroupControl.runAction 是 for 循环发 18 个包
                   (见 ActionGroupControl.py:124-129), 那是串口拥塞/帧抖动的来源。
  SimBoard     —— Windows 上跑的行为模拟器 (gait_sim.py)。
                   自带时钟, 按被告知的 duration 推进 *模拟时间*, 不依赖真实 sleep,
                   所以 Windows 上 15ms 的 sleep 粒度不会让测试结果随机。
  NullBoard    —— 只记录不发送 (干跑/延迟测试)。

谁先用谁: 先在 Windows 上用 SimBoard 把 runner 的收帧/采样/门控/奖励跑通,
确认了再把 True 换成 SerialBoard 部署到 Pi —— 上层代码一行不改。
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

from ..core.servo_map import TOTAL_SERVOS


class BoardError(RuntimeError):
    """硬件层异常 (串口打不开, SDK 缺依赖等)"""


class BoardBackend(ABC):
    """舵机/IMU 的最小抽象。

    只放 parametric_runner 真正用得到的 4 个操作 —— 故意不做成 Hiwonder Board 的
    完整封装, 那样 mock 和真机两边都要维护一大堆用不到的方法。
    """

    # ---- 发送 ----
    @abstractmethod
    def send_frame(self, pulses: Sequence[float], duration_ms: float) -> None:
        """把一帧 18 个舵机位置发给硬件 (可在内部合并成一次批量写)。

        pulses       : 0-1000 的 18 个目标位置
        duration_ms  : 舵机自身插值到目标位置的时间 (帧间隔)
        """

    # ---- 回读 ----
    @abstractmethod
    def read_imu(self) -> Tuple[float, float, float]:
        """返回 (ax, ay, az) 加速度 (m/s^2)。摔倒检测靠它。"""

    @abstractmethod
    def read_position(self, servo_id: int) -> Optional[int]:
        """读单个舵机当前位置 (0-1000)。硬件不支持或超时返回 None。

        注意: 这是 *阻塞的请求-应答*, 一次串口往返。调用方必须限制频率 ——
        18 个舵机逐帧全读会把帧率直接打崩 (ros_robot_controller_sdk.py:433
        里是 self.bus_servo_queue.get(block=True))。
        """

    # ---- 生命周期 ----
    def reset_pose(self) -> None:
        """可选: 回到站立中位。子类按需实现。"""

    def close(self) -> None:  # pragma: no cover - 默认无资源
        """释放资源 (关串口等)"""

    def __enter__(self) -> "BoardBackend":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class NullBoard(BoardBackend):
    """干跑: 只数帧, 不发任何东西。用于延迟/帧数自检。"""

    def __init__(self) -> None:
        self.frames_sent = 0
        self.last_duration_ms: Optional[float] = None
        self.positions: List[float] = [500.0] * TOTAL_SERVOS

    def send_frame(self, pulses: Sequence[float], duration_ms: float) -> None:
        if len(pulses) != TOTAL_SERVOS:
            raise BoardError(f"期望 {TOTAL_SERVOS} 个舵机, 收到 {len(pulses)}")
        self.positions = [float(p) for p in pulses]
        self.last_duration_ms = float(duration_ms)
        self.frames_sent += 1

    def read_imu(self) -> Tuple[float, float, float]:
        return (0.0, 0.0, 9.81)

    def read_position(self, servo_id: int) -> Optional[int]:
        if 1 <= servo_id <= TOTAL_SERVOS:
            return int(self.positions[servo_id - 1])
        return None


class SerialBoard(BoardBackend):
    """真机后端 (树莓派)。

    用法 (在 Pi 上):
        board = SerialBoard(device="/dev/ttyAMA0", baudrate=1000000)
        runner = ParametricRunner(base_action, board)

    Hiwonder SDK 的 import 放在方法里而不是模块顶层 —— 它 import serial,
    在 Windows 开发机上会 ModuleNotFoundError, 那样整个 tonypi_cli 都装不了。
    """

    def __init__(self, device: str = "/dev/ttyAMA0", baudrate: int = 1000000,
                 sdk_path: Optional[str] = None):
        self.device = device
        self.baudrate = baudrate
        self._board = None
        try:
            import sys
            if sdk_path and sdk_path not in sys.path:
                sys.path.insert(0, sdk_path)
            from hiwonder import ros_robot_controller_sdk as rrc   # noqa: WPS433
            self._rrc = rrc
        except Exception as e:                                      # pragma: no cover
            raise BoardError(
                f"Hiwonder SDK 加载失败 ({e.__class__.__name__}: {e})。"
                f"真机请确认 sdk_path 指向 TonyPi/ 目录; Windows 开发请改用 SimBoard。"
            ) from e

    def _connect(self):
        if self._board is None:
            try:
                self._board = self._rrc.Board(device=self.device,
                                             baudrate=self.baudrate)
                self._board.enable_reception()
            except Exception as e:                                  # pragma: no cover
                raise BoardError(f"打开串口 {self.device} 失败: {e}") from e
        return self._board

    def send_frame(self, pulses: Sequence[float], duration_ms: float) -> None:
        """一次批量写全部舵机 —— 这是本类和官方实现的核心差别。

        官方 ActionGroupControl.runAction 是:
            for i in ...: set_bus_servo_pulse(i+1, act[2+i], act[1])
        而 set_bus_servo_pulse 转手就是 board.bus_servo_set_position(t, [[id, pulse]]),
        即每次只带一个舵机。这里直接把 18 个 [id, pulse] 组成一个列表,
            拼成一个串口包发出去: 18 倍少的包, 帧与帧之间的抖动也一起消掉。
        """
        if len(pulses) != TOTAL_SERVOS:
            raise BoardError(f"期望 {TOTAL_SERVOS} 个舵机, 收到 {len(pulses)}")
        board = self._connect()
        positions = [[i + 1, int(round(max(0, min(1000, float(p)))))]
                     for i, p in enumerate(pulses)]
        # duration 单位: SDK 要秒
        board.bus_servo_set_position(float(duration_ms) / 1000.0, positions)

    def read_imu(self) -> Tuple[float, float, float]:
        board = self._connect()
        try:
            accel = board.get_imu()
            return float(accel[0]), float(accel[1]), float(accel[2])
        except Exception:                                            # pragma: no cover
            return (0.0, 0.0, 0.0)

    def read_position(self, servo_id: int) -> Optional[int]:
        board = self._connect()
        try:
            v = board.bus_servo_read_position(servo_id)
            return None if v is None else int(v)
        except Exception:                                            # pragma: no cover
            return None

    def reset_pose(self) -> None:
        self.send_frame([500.0] * TOTAL_SERVOS, 500)

    def close(self) -> None:
        if self._board is not None:
            try:
                self._board.close()
            except Exception:                                        # pragma: no cover
                pass
            self._board = None
