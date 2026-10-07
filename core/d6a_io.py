import struct
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np

# 树莓派 HiwonderSDK 的 ActionGroupControl 只认 SQLite 格式 d6a
# (表: ActionGroup(Index, Time, Servo1..Servo18))
D6A_SQLITE_SCHEMA = """CREATE TABLE [ActionGroup](
                    [Index] INTEGER PRIMARY KEY AUTOINCREMENT
                    NOT NULL ON CONFLICT FAIL
                    UNIQUE ON CONFLICT ABORT,
                    Time INT,
                    Servo1 INT, Servo2 INT, Servo3 INT, Servo4 INT,
                    Servo5 INT, Servo6 INT, Servo7 INT, Servo8 INT,
                    Servo9 INT, Servo10 INT, Servo11 INT, Servo12 INT,
                    Servo13 INT, Servo14 INT, Servo15 INT, Servo16 INT,
                    Servo17 INT, Servo18 INT)"""


class D6aParseError(Exception):
    pass


class D6aReader:
    SERVO_COUNT = 18
    SERVO_NAMES = [
        'left_hip', 'left_knee', 'left_ankle',
        'right_hip', 'right_knee', 'right_ankle',
        'left_arm', 'left_elbow', 'left_wrist',
        'right_arm', 'right_elbow', 'right_wrist',
        'head_pan', 'head_tilt', 'head_swing',
        'tail_1', 'tail_2', 'tail_3'
    ]

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"D6a file not found: {file_path}")

    def read(self) -> Dict[str, Any]:
        with open(self.file_path, 'rb') as f:
            header = f.read(16)

        if header[:16].startswith(b'SQLite format 3'):
            return self._parse_sqlite_format()

        with open(self.file_path, 'rb') as f:
            data = f.read()

        if len(data) < 8:
            raise D6aParseError("File too small to be valid d6a")

        if data[:4] == b'D6AF':
            return self._parse_binary_format(data)

        return self._parse_text_format(data)

    def _parse_sqlite_format(self) -> Dict[str, Any]:
        try:
            import sqlite3

            conn = sqlite3.connect(str(self.file_path))
            cursor = conn.cursor()

            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]

            frames = []

            table_name = None
            if 'ActionGroup' in tables:
                table_name = 'ActionGroup'
            elif 'action_group' in tables:
                table_name = 'action_group'
            elif 'action' in tables:
                table_name = 'action'

            if table_name:
                cursor.execute(f"SELECT * FROM {table_name} ORDER BY \"Index\"")
                rows = cursor.fetchall()

                servo_cols = [i for i, desc in enumerate(cursor.description)
                              if desc[0].startswith('Servo')]

                if not servo_cols and len(rows) > 0:
                    servo_cols = list(range(1, min(19, len(rows[0]))))

                for row in rows:
                    if len(servo_cols) > 0:
                        try:
                            frame = [int(float(row[col])) for col in servo_cols[:self.SERVO_COUNT]]
                            frames.append(frame)
                        except (ValueError, TypeError, IndexError):
                            continue

            conn.close()

            if not frames:
                return {
                    'format': 'sqlite_empty',
                    'servo_count': self.SERVO_COUNT,
                    'frame_count': 0,
                    'frames': [],
                    'servo_names': self.SERVO_NAMES
                }

            return {
                'format': 'sqlite',
                'servo_count': self.SERVO_COUNT,
                'frame_count': len(frames),
                'frames': frames,
                'servo_names': self.SERVO_NAMES
            }

        except Exception as e:
            raise D6aParseError(f"Failed to parse SQLite format: {e}")

    def _parse_binary_format(self, data: bytes) -> Dict[str, Any]:
        try:
            version = struct.unpack('<H', data[4:6])[0]
            servo_count = struct.unpack('<H', data[6:8])[0]

            offset = 8
            frames = []

            while offset < len(data) - 4:
                frame_size = struct.unpack('<I', data[offset:offset+4])[0]
                offset += 4

                if frame_size == 0 or offset + frame_size > len(data):
                    break

                frame_data = data[offset:offset+frame_size]
                offset += frame_size

                servo_values = []
                for i in range(min(servo_count, len(frame_data) // 2)):
                    value = struct.unpack('<H', frame_data[i*2:(i+1)*2])[0]
                    servo_values.append(value)

                while len(servo_values) < servo_count:
                    servo_values.append(500)

                frames.append(servo_values)

            return {
                'format': 'binary',
                'version': version,
                'servo_count': servo_count,
                'frame_count': len(frames),
                'frames': frames,
                'servo_names': self.SERVO_NAMES[:servo_count]
            }

        except Exception as e:
            raise D6aParseError(f"Failed to parse binary format: {e}")

    def _parse_text_format(self, data: bytes) -> Dict[str, Any]:
        try:
            text = data.decode('utf-8', errors='ignore')
            lines = [l.strip() for l in text.split('\n') if l.strip() and not l.startswith('#')]

            frames = []
            for line in lines:
                parts = line.split()
                if len(parts) >= self.SERVO_COUNT:
                    try:
                        frame = [int(p) for p in parts[:self.SERVO_COUNT]]
                        frames.append(frame)
                    except ValueError:
                        continue

            if not frames:
                return self._parse_simple_text(text)

            return {
                'format': 'text',
                'servo_count': self.SERVO_COUNT,
                'frame_count': len(frames),
                'frames': frames,
                'servo_names': self.SERVO_NAMES
            }

        except Exception as e:
            raise D6aParseError(f"Failed to parse text format: {e}")

    def _parse_simple_text(self, text: str) -> Dict[str, Any]:
        lines = text.split('\n')
        frames = []

        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            parts = line.split(',')
            if len(parts) >= self.SERVO_COUNT:
                try:
                    frame = [int(p.strip()) for p in parts[:self.SERVO_COUNT]]
                    frames.append(frame)
                except ValueError:
                    continue

        if not frames:
            raise D6aParseError("Could not parse any valid frames")

        return {
            'format': 'simple_text',
            'servo_count': self.SERVO_COUNT,
            'frame_count': len(frames),
            'frames': frames,
            'servo_names': self.SERVO_NAMES
        }

    def get_statistics(self) -> Dict[str, Any]:
        data = self.read()
        frames = np.array(data['frames'])

        stats = {
            'file': str(self.file_path),
            'frame_count': len(frames),
            'servo_count': len(frames[0]) if len(frames) > 0 else 0,
        }

        for i, name in enumerate(data.get('servo_names', self.SERVO_NAMES)):
            if i < len(frames[0]):
                stats[f'{name}_mean'] = float(np.mean(frames[:, i]))
                stats[f'{name}_std'] = float(np.std(frames[:, i]))
                stats[f'{name}_min'] = float(np.min(frames[:, i]))
                stats[f'{name}_max'] = float(np.max(frames[:, i]))

        left_hip_idx = 0
        right_hip_idx = 3
        if len(frames[0]) > max(left_hip_idx, right_hip_idx):
            stats['hip_asymmetry'] = float(np.mean(frames[:, left_hip_idx] - frames[:, right_hip_idx]))
            stats['left_hip_mean'] = float(np.mean(frames[:, left_hip_idx]))
            stats['right_hip_mean'] = float(np.mean(frames[:, right_hip_idx]))

        return stats


class D6aWriter:
    def __init__(self, servo_count: int = 18):
        self.servo_count = servo_count

    def write(self, file_path: str, frames: List[List[int]], format: str = 'binary'):
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)

        if format == 'binary':
            self._write_binary(file_path, frames)
        elif format == 'sqlite':
            self._write_sqlite(file_path, frames)
        else:
            self._write_text(file_path, frames)

    def _write_sqlite(self, file_path: str, frames: List[List[int]]):
        """写成树莓派 HiwonderSDK 可直接播放的 SQLite d6a"""
        import sqlite3

        if Path(file_path).exists():
            Path(file_path).unlink()

        conn = sqlite3.connect(str(file_path))
        cursor = conn.cursor()
        cursor.execute(D6A_SQLITE_SCHEMA)

        for frame in frames:
            servo_values = [int(v) for v in frame[:self.servo_count]]
            while len(servo_values) < self.servo_count:
                servo_values.append(500)
            # Time(每帧时长 ms) + Servo1..18; 原版 go_forward 用 50ms/帧
            cursor.execute(
                "INSERT INTO ActionGroup (Time, " +
                ", ".join(f"Servo{i+1}" for i in range(self.servo_count)) + ") " +
                "VALUES (?, " + ", ".join(["?"] * self.servo_count) + ")",
                [50] + servo_values
            )

        conn.commit()
        conn.close()

    def _write_binary(self, file_path: str, frames: List[List[int]]):
        with open(file_path, 'wb') as f:
            header = b'D6AFILE\x00'
            f.write(header)

            version = 1
            f.write(struct.pack('<H', version))
            f.write(struct.pack('<H', self.servo_count))

            for frame in frames:
                servo_values = frame[:self.servo_count]
                while len(servo_values) < self.servo_count:
                    servo_values.append(500)

                frame_bytes = b''
                for val in servo_values:
                    frame_bytes += struct.pack('<H', val)

                f.write(struct.pack('<I', len(frame_bytes)))
                f.write(frame_bytes)

    def _write_text(self, file_path: str, frames: List[List[int]]):
        with open(file_path, 'w') as f:
            f.write("# D6A Text Format\n")
            f.write(f"# Servo Count: {self.servo_count}\n")
            f.write(f"# Frame Count: {len(frames)}\n")

            for frame in frames:
                servo_values = frame[:self.servo_count]
                while len(servo_values) < self.servo_count:
                    servo_values.append(500)
                f.write(','.join(str(v) for v in servo_values) + '\n')
