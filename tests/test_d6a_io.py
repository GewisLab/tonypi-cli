import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tonypi_cli.core.d6a_io import D6aReader, D6aWriter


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
