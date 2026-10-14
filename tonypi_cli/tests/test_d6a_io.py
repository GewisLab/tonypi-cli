import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tonypi_cli.core.d6a_io import D6aReader, D6aWriter, d6a_roundtrip_ok


class TestD6aSqlite:
    """真机 SQLite 格式 (官方 ActionGroups 兼容)"""

    def test_sqlite_roundtrip(self, tmp_path):
        """写 SQLite -> 读回, 帧与时间保持"""
        out = tmp_path / "rt.d6a"
        frames = [[500] * 18, [510, 490] + [500] * 16]
        times = [100, 150]
        D6aWriter().write(str(out), frames, times)

        data = D6aReader(str(out)).read()
        assert data['format'] == 'sqlite'
        assert data['frame_count'] == 2
        assert data['times'] == [100, 150]
        assert data['frames'][1][:2] == [510, 490]
        assert len(data['frames'][0]) == 18

    def test_sqlite_schema_matches_official(self, tmp_path):
        """schema 文本与官方 convert.py 一致"""
        import sqlite3
        out = tmp_path / "schema.d6a"
        D6aWriter().write(str(out), [[500] * 18])
        conn = sqlite3.connect(str(out))
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name='ActionGroup'"
        ).fetchone()[0]
        conn.close()
        assert "CREATE TABLE ActionGroup" in sql
        assert "Servo18 INT" in sql
        assert "AUTOINCREMENT" in sql

    def test_write_clips_to_official_range(self, tmp_path):
        """值域裁剪到 0-1000"""
        out = tmp_path / "clip.d6a"
        D6aWriter().write(str(out), [[-50] + [1500] * 17])
        data = D6aReader(str(out)).read()
        assert min(data['frames'][0]) >= 0
        assert max(data['frames'][0]) <= 1000

    def test_official_action_group_readable(self):
        """官方标准动作组可读 (若 ActionGroups 在仓库内)"""
        ag = Path(__file__).parent.parent / "ActionGroups" / "go.d6a"
        if not ag.exists():
            pytest.skip("ActionGroups 不在仓库内")
        data = D6aReader(str(ag)).read()
        assert data['format'] == 'sqlite'
        assert data['frame_count'] > 0
        assert len(data['times']) == data['frame_count']
        assert d6a_roundtrip_ok(str(ag))


class TestD6aIO:
    """测试d6a文件读写"""

    def test_d6a_writer_creates_text(self, tmp_path):
        """测试文本格式写入"""
        output_file = tmp_path / "test_output.txt"

        writer = D6aWriter(servo_count=18)
        frames = [
            [500] * 18,
            [510, 520] + [500] * 16,
            [490, 480] + [500] * 16,
        ]
        writer.write(str(output_file), frames, format='text')

        assert output_file.exists()

        reader = D6aReader(str(output_file))
        data = reader.read()

        assert data['frame_count'] == 3
        assert data['servo_count'] == 18

    def test_d6a_writer_creates_text_format(self, tmp_path):
        """测试文本格式内容"""
        output_file = tmp_path / "test_output.txt"

        writer = D6aWriter(servo_count=18)
        frames = [
            [500] * 18,
            [510, 520] + [500] * 16,
        ]
        writer.write(str(output_file), frames, format='text')

        assert output_file.exists()

        content = output_file.read_text()
        assert '# D6A Text Format' in content

    def test_d6a_reader_statistics(self, tmp_path):
        """测试统计信息计算"""
        output_file = tmp_path / "test_stats.d6a"

        writer = D6aWriter(servo_count=18)
        frames = [[500 + i * 10 if j == 0 else 500 for j in range(18)] for i in range(10)]
        writer.write(str(output_file), frames, format='text')

        reader = D6aReader(str(output_file))
        stats = reader.get_statistics()

        assert stats['frame_count'] == 10
        assert stats['servo_count'] == 18
        assert 'left_hip_mean' in stats
        assert 'hip_asymmetry' in stats
