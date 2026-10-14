"""
d6a 文件读写
============

真机格式（已用官方 ActionGroups 108 个标准动作组验证）:
  SQLite 3 数据库, 单表 ActionGroup:
    [Index] INTEGER PRIMARY KEY AUTOINCREMENT,
    Time INT,              -- 帧间隔时间 (ms)
    Servo1 INT ... Servo18 INT  -- 18 路舵机位置 (0-1000, 中位 500)
  与官方 GUI (TonyPi 1.20) 的"打开动作文件/保存动作文件"一致,
  也与官方 ActionGroups/convert.py 生成的 schema 完全一致。

兼容读取: 旧版自定义二进制 (D6AF/魔法头) 与文本格式 (仅读, 用于调试)。
写出默认 SQLite —— 产物可直接拷到树莓派 /home/pi/TonyPi/ActionGroups 使用。
"""
import sqlite3
import struct
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np

from .servo_map import (
    SERVO_NAMES, SERVO_CN, TOTAL_SERVOS, SERVO_MIN, SERVO_MAX, SERVO_MID,
    DEFAULT_TIME_MS, TIME_MIN_MS, HIP_PITCH_COLS,
)


class D6aParseError(Exception):
    pass


def _pad_row(values: List[int], n: int = TOTAL_SERVOS, fill: int = SERVO_MID) -> List[int]:
    """补足/截断到 n 列"""
    out = [int(v) for v in values[:n]]
    while len(out) < n:
        out.append(fill)
    return out


class D6aReader:
    SERVO_COUNT = TOTAL_SERVOS
    SERVO_NAMES = SERVO_NAMES

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"D6a file not found: {file_path}")

    def read(self) -> Dict[str, Any]:
        """
        读取 d6a, 返回:
          format, frames (N x 18 list), times (N ms list),
          servo_names, frame_count, servo_count
        """
        with open(self.file_path, 'rb') as f:
            header = f.read(16)

        if header.startswith(b'SQLite format 3'):
            return self._parse_sqlite_format()

        with open(self.file_path, 'rb') as f:
            data = f.read()

        if len(data) < 8:
            raise D6aParseError("File too small to be valid d6a")

        if data[:4] == b'D6AF' or data[:8] == b'D6AFILE\x00':
            return self._parse_binary_format(data)

        return self._parse_text_format(data)

    def _parse_sqlite_format(self) -> Dict[str, Any]:
        try:
            conn = sqlite3.connect(str(self.file_path))
            cursor = conn.cursor()

            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]

            table_name = None
            for cand in ('ActionGroup', 'action_group', 'action'):
                if cand in tables:
                    table_name = cand
                    break

            frames: List[List[int]] = []
            times: List[int] = []

            if table_name:
                cursor.execute(f'SELECT * FROM "{table_name}" ORDER BY "Index"')
                rows = cursor.fetchall()
                col_names = [desc[0] for desc in cursor.description]

                # 定位列与时间列
                servo_idx = []
                for i, cn in enumerate(col_names):
                    if cn.lower().startswith('servo'):
                        servo_idx.append(i)
                if not servo_idx:
                    # 兼容无表头命名: Index, Time, Servo1...
                    servo_idx = list(range(2, min(2 + TOTAL_SERVOS, len(col_names))))

                time_idx = None
                for i, cn in enumerate(col_names):
                    if cn.lower() == 'time':
                        time_idx = i
                        break

                for row in rows:
                    frames.append(_pad_row([row[i] for i in servo_idx]))
                    if time_idx is not None and row[time_idx] is not None:
                        try:
                            times.append(int(row[time_idx]))
                        except (TypeError, ValueError):
                            times.append(DEFAULT_TIME_MS)
                    else:
                        times.append(DEFAULT_TIME_MS)

            conn.close()

            if not frames:
                return {
                    'format': 'sqlite_empty',
                    'servo_count': TOTAL_SERVOS,
                    'frame_count': 0,
                    'frames': [],
                    'times': [],
                    'servo_names': list(SERVO_NAMES),
                }

            return {
                'format': 'sqlite',
                'servo_count': TOTAL_SERVOS,
                'frame_count': len(frames),
                'frames': frames,
                'times': times,
                'servo_names': list(SERVO_NAMES),
            }

        except D6aParseError:
            raise
        except Exception as e:
            raise D6aParseError(f"Failed to parse SQLite format: {e}")

    def _parse_binary_format(self, data: bytes) -> Dict[str, Any]:
        """旧版自定义二进制格式 (兼容读)"""
        try:
            if data[:8] == b'D6AFILE\x00':
                version = struct.unpack('<H', data[8:10])[0]
                servo_count = struct.unpack('<H', data[10:12])[0]
                offset = 12
            else:  # b'D6AF'
                version = struct.unpack('<H', data[4:6])[0]
                servo_count = struct.unpack('<H', data[6:8])[0]
                offset = 8

            frames = []
            while offset < len(data) - 4:
                frame_size = struct.unpack('<I', data[offset:offset + 4])[0]
                offset += 4
                if frame_size == 0 or offset + frame_size > len(data):
                    break
                frame_data = data[offset:offset + frame_size]
                offset += frame_size

                servo_values = []
                for i in range(min(servo_count, len(frame_data) // 2)):
                    value = struct.unpack('<H', frame_data[i * 2:(i + 1) * 2])[0]
                    servo_values.append(value)
                frames.append(_pad_row(servo_values))

            return {
                'format': 'binary',
                'version': version,
                'servo_count': TOTAL_SERVOS,
                'frame_count': len(frames),
                'frames': frames,
                'times': [DEFAULT_TIME_MS] * len(frames),
                'servo_names': list(SERVO_NAMES),
            }
        except Exception as e:
            raise D6aParseError(f"Failed to parse binary format: {e}")

    def _parse_text_format(self, data: bytes) -> Dict[str, Any]:
        try:
            text = data.decode('utf-8', errors='ignore')
            frames = []
            for line in text.split('\n'):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.replace(',', ' ').split()
                try:
                    vals = [int(p) for p in parts[:TOTAL_SERVOS]]
                except ValueError:
                    continue
                if len(vals) >= TOTAL_SERVOS:
                    frames.append(_pad_row(vals))
                elif len(vals) >= 16:
                    # 16 列: 手爪补 500
                    frames.append(_pad_row(vals))

            if not frames:
                raise D6aParseError("Could not parse any valid frames")

            return {
                'format': 'text',
                'servo_count': TOTAL_SERVOS,
                'frame_count': len(frames),
                'frames': frames,
                'times': [DEFAULT_TIME_MS] * len(frames),
                'servo_names': list(SERVO_NAMES),
            }
        except D6aParseError:
            raise
        except Exception as e:
            raise D6aParseError(f"Failed to parse text format: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """基于真实舵机映射的统计"""
        data = self.read()
        frames = np.array(data['frames']) if data['frames'] else np.zeros((0, TOTAL_SERVOS))
        times = np.array(data['times']) if data.get('times') else np.array([])

        stats: Dict[str, Any] = {
            'file': str(self.file_path),
            'format': data.get('format', '?'),
            'frame_count': data['frame_count'],
            'servo_count': TOTAL_SERVOS,
        }

        if len(frames) == 0:
            return stats

        for i, (name, cn) in enumerate(zip(SERVO_NAMES, SERVO_CN)):
            col = frames[:, i]
            stats[f'{name}_mean'] = float(np.mean(col))
            stats[f'{name}_std'] = float(np.std(col))
            stats[f'{name}_min'] = float(np.min(col))
            stats[f'{name}_max'] = float(np.max(col))
            stats[f'{name}_cn'] = cn

        # 关键指标: 左右髋屈伸不对称 (走路偏移的主因)
        r_hip = frames[:, HIP_PITCH_COLS[0]]
        l_hip = frames[:, HIP_PITCH_COLS[1]]
        stats['right_hip_pitch_mean'] = float(np.mean(r_hip))
        stats['left_hip_pitch_mean'] = float(np.mean(l_hip))
        stats['hip_asymmetry'] = float(np.mean(r_hip) - np.mean(l_hip))

        # 兼容旧字段名 (encoder/prior 曾用 left_hip_mean 等)
        stats['left_hip_mean'] = stats['left_hip_pitch_mean']
        stats['right_hip_mean'] = stats['right_hip_pitch_mean']
        stats['left_hip_std'] = float(np.std(l_hip))
        stats['right_hip_std'] = float(np.std(r_hip))
        stats['left_hip_min'] = float(np.min(l_hip))
        stats['left_hip_max'] = float(np.max(l_hip))
        stats['right_hip_min'] = float(np.min(r_hip))
        stats['right_hip_max'] = float(np.max(r_hip))

        if len(times):
            stats['mean_frame_time_ms'] = float(np.mean(times))
            stats['total_time_ms'] = float(np.sum(times))

        return stats


class D6aWriter:
    """写 d6a —— 默认输出真机 SQLite 格式"""

    # 与官方 ActionGroups/convert.py 的 schema 文本完全一致 (含换行)
    SQL_CREATE = '''CREATE TABLE ActionGroup([Index] INTEGER PRIMARY KEY AUTOINCREMENT
    NOT NULL ON CONFLICT FAIL
    UNIQUE ON CONFLICT ABORT,
    Time INT,
    Servo1 INT,
    Servo2 INT,
    Servo3 INT,
    Servo4 INT,
    Servo5 INT,
    Servo6 INT,
    Servo7 INT,
    Servo8 INT,
    Servo9 INT,
    Servo10 INT,
    Servo11 INT,
    Servo12 INT,
    Servo13 INT,
    Servo14 INT,
    Servo15 INT,
    Servo16 INT,
    Servo17 INT,
    Servo18 INT)'''

    def __init__(self, servo_count: int = TOTAL_SERVOS):
        self.servo_count = servo_count

    def write(
        self,
        file_path: str,
        frames: List[List[int]],
        times: Optional[List[int]] = None,
        format: str = 'sqlite',
    ):
        """
        写 d6a 文件。
        format: 'sqlite' (默认, 真机兼容) | 'binary' (旧调试格式) | 'text'
        times: 每帧时间 ms, 缺省用 DEFAULT_TIME_MS
        """
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)

        if times is None:
            times = [DEFAULT_TIME_MS] * len(frames)
        # 时间对齐 + 下限保护
        times = [max(TIME_MIN_MS, int(t)) for t in list(times)[:len(frames)]]
        while len(times) < len(frames):
            times.append(DEFAULT_TIME_MS)

        if format == 'sqlite':
            self._write_sqlite(file_path, frames, times)
        elif format == 'binary':
            self._write_binary(file_path, frames)
        else:
            self._write_text(file_path, frames)

    def _write_sqlite(self, file_path: str, frames: List[List[int]], times: List[int]):
        """按官方 schema 写 SQLite —— 产物与 GUI/convert.py 完全一致"""
        path = Path(file_path)
        if path.exists():
            path.unlink()

        conn = sqlite3.connect(str(path))
        try:
            cur = conn.cursor()
            cur.execute(self.SQL_CREATE)

            rows = []
            for frame, t in zip(frames, times):
                vals = _pad_row(frame)
                vals = [max(SERVO_MIN, min(SERVO_MAX, int(v))) for v in vals]
                rows.append((int(t), *vals))

            cur.executemany(
                '''INSERT INTO ActionGroup(Time,
                   Servo1, Servo2, Servo3, Servo4, Servo5, Servo6, Servo7, Servo8,
                   Servo9, Servo10, Servo11, Servo12, Servo13, Servo14, Servo15,
                   Servo16, Servo17, Servo18)
                   VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                rows,
            )
            conn.commit()
        finally:
            conn.close()

    def _write_binary(self, file_path: str, frames: List[List[int]]):
        """旧调试格式 (非真机)"""
        with open(file_path, 'wb') as f:
            f.write(b'D6AFILE\x00')
            f.write(struct.pack('<H', 1))
            f.write(struct.pack('<H', self.servo_count))
            for frame in frames:
                servo_values = _pad_row(frame, self.servo_count)
                frame_bytes = b''.join(struct.pack('<H', v) for v in servo_values)
                f.write(struct.pack('<I', len(frame_bytes)))
                f.write(frame_bytes)

    def _write_text(self, file_path: str, frames: List[List[int]]):
        with open(file_path, 'w') as f:
            f.write("# D6A Text Format (debug only, NOT for robot)\n")
            for frame in frames:
                vals = _pad_row(frame, self.servo_count)
                f.write(','.join(str(v) for v in vals) + '\n')


def d6a_roundtrip_ok(path: str) -> bool:
    """验证: 读->写->读 幂等 (用于闭环自检)"""
    import tempfile, os
    reader = D6aReader(path)
    data = reader.read()
    if data['frame_count'] == 0:
        return False
    tmp = tempfile.mktemp(suffix='.d6a')
    try:
        D6aWriter().write(tmp, data['frames'], data.get('times'))
        data2 = D6aReader(tmp).read()
        return (data['frames'] == data2['frames']
                and data.get('times') == data2.get('times')
                and data2['format'] == 'sqlite')
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
