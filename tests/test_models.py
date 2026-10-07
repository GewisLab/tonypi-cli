import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tonypi_cli.models.surrogate import (
    GaussianProcessModel,
    RewardComputer,
    EnsembleModel
)


class TestSurrogateModels:
    """测试代理模型"""

    def test_gaussian_process_fit_predict(self):
        """测试高斯过程拟合和预测"""
        model = GaussianProcessModel()

        X_train = np.array([
            [0.0, 1.0, 1.0, 1.0],
            [2.0, 1.0, 1.0, 1.0],
            [4.0, 1.0, 1.0, 1.0],
        ])
        y_train = np.array([0.3, 0.5, 0.7])

        model.fit(X_train, y_train)

        X_test = np.array([[1.0, 1.0, 1.0, 1.0]])
        pred = model.predict(X_test)

        assert len(pred) == 1
        assert 0.0 <= pred[0] <= 1.0

    def test_gaussian_process_with_uncertainty(self):
        """测试高斯过程不确定性预测"""
        model = GaussianProcessModel()

        X_train = np.array([
            [0.0, 1.0, 1.0, 1.0],
            [2.0, 1.0, 1.0, 1.0],
        ])
        y_train = np.array([0.3, 0.7])

        model.fit(X_train, y_train)

        X_test = np.array([[1.0, 1.0, 1.0, 1.0]])
        mean, std = model.predict_with_uncertainty(X_test)

        assert len(mean) == 1
        assert len(std) == 1
        assert std[0] >= 0

    def test_ensemble_model(self):
        """测试集成模型"""
        model = EnsembleModel(n_models=3)

        X_train = np.array([
            [0.0, 1.0, 1.0, 1.0],
            [2.0, 1.0, 1.0, 1.0],
        ])
        y_train = np.array([0.3, 0.7])

        model.fit(X_train, y_train)

        X_test = np.array([[1.0, 1.0, 1.0, 1.0]])
        mean, std = model.predict_with_uncertainty(X_test)

        assert len(mean) == 1
        assert std[0] >= 0


class TestRewardComputer:
    """测试奖励计算"""

    def test_rating_to_reward(self):
        """测试评分转奖励"""
        assert 0.0 <= RewardComputer.compute_reward_from_rating(1) <= 0.25
        assert 0.25 <= RewardComputer.compute_reward_from_rating(3) <= 0.5
        assert 0.75 <= RewardComputer.compute_reward_from_rating(5) <= 1.0

    def test_direction_to_reward(self):
        """测试方向转奖励"""
        assert RewardComputer.compute_reward_from_direction(0) == 1.0
        assert RewardComputer.compute_reward_from_direction(-10) == 0.1
        assert RewardComputer.compute_reward_from_direction(10) == 0.1
        assert RewardComputer.compute_reward_from_direction(5) == 0.5

    def test_comparative_reward(self):
        """测试比较奖励"""
        r_a, r_b = RewardComputer.compute_reward_comparative('A')
        assert r_a > r_b

        r_a, r_b = RewardComputer.compute_reward_comparative('B')
        assert r_b > r_a

        r_a, r_b = RewardComputer.compute_reward_comparative('same')
        assert r_a == r_b
