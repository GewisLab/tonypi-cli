import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tonypi_cli.feedback.types import HumanFeedback, OptimizationWeights, DIRECTION_BIAS_LEVELS


class TestFeedbackTypes:
    """测试反馈类型"""

    def test_human_feedback_to_dict(self):
        """测试反馈转字典"""
        feedback = HumanFeedback(
            action_id="test_001",
            rating=4,
            direction_bias=-3
        )

        data = feedback.to_dict()

        assert data['action_id'] == "test_001"
        assert data['rating'] == 4
        assert data['direction_bias'] == -3

    def test_human_feedback_from_dict(self):
        """测试从字典创建反馈"""
        data = {
            'action_id': 'test_002',
            'rating': 3,
            'direction_bias': 5
        }

        feedback = HumanFeedback.from_dict(data)

        assert feedback.action_id == "test_002"
        assert feedback.rating == 3
        assert feedback.direction_bias == 5

    def test_optimization_weights(self):
        """测试优化权重"""
        weights = OptimizationWeights(
            stability=0.6,
            straightness=0.3,
            speed=0.1
        )

        assert weights.validate()
        assert weights.to_dict()['stability'] == 0.6

    def test_direction_bias_levels(self):
        """测试方向等级"""
        assert len(DIRECTION_BIAS_LEVELS) == 21
        assert DIRECTION_BIAS_LEVELS[0] == '偏左10(严重左偏)'
        assert DIRECTION_BIAS_LEVELS[10] == '直行'
        assert DIRECTION_BIAS_LEVELS[20] == '偏右10(严重右偏)'
