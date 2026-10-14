from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np
from scipy.stats import norm


class AcquisitionFunction(ABC):
    """
    采集函数基类
    决定下一步探索哪里
    """

    @abstractmethod
    def evaluate(self, X_candidates: np.ndarray, model, best_reward: float) -> np.ndarray:
        """评估候选点, 返回得分"""
        pass


class UCB(AcquisitionFunction):
    """
    Upper Confidence Bound
    平衡探索和利用
    """

    def __init__(self, beta: float = 2.0):
        self.beta = beta

    def evaluate(self, X_candidates: np.ndarray, model, best_reward: float) -> np.ndarray:
        """UCB = mean + beta * std"""
        mean, std = model.predict_with_uncertainty(X_candidates)
        return mean + self.beta * std


class ExpectedImprovement(AcquisitionFunction):
    """
    Expected Improvement
    关注改进的可能性
    """

    def __init__(self, epsilon: float = 0.01):
        self.epsilon = epsilon

    def evaluate(self, X_candidates: np.ndarray, model, best_reward: float) -> np.ndarray:
        """EI (最大化场景) = E[max(0, y - best)] — 奖励越大越好"""
        mean, std = model.predict_with_uncertainty(X_candidates)

        std = np.maximum(std, 1e-9)

        improvement = mean - best_reward - self.epsilon
        z = improvement / std

        ei = improvement * norm.cdf(z) + std * norm.pdf(z)

        ei[std < 1e-9] = 0.0

        return ei


class ThompsonSampling(AcquisitionFunction):
    """
    Thompson Sampling
    从后验分布采样, 自然平衡探索利用
    """

    def __init__(self):
        pass

    def evaluate(self, X_candidates: np.ndarray, model, best_reward: float) -> np.ndarray:
        """Thompson: 从后验采样"""
        mean, std = model.predict_with_uncertainty(X_candidates)

        samples = np.random.normal(mean, std)

        return samples


class PrivacyAwareAcquisition(AcquisitionFunction):
    """
    隐私感知采集函数
    当不确定性高时倾向于探索
    当不确定性低时倾向于利用
    """

    def __init__(self, base_acquisition: AcquisitionFunction, exploration_weight: float = 0.5):
        self.base_acquisition = base_acquisition
        self.exploration_weight = exploration_weight

    def evaluate(self, X_candidates: np.ndarray, model, best_reward: float) -> np.ndarray:
        base_scores = self.base_acquisition.evaluate(X_candidates, model, best_reward)

        _, std = model.predict_with_uncertainty(X_candidates)
        normalized_std = std / (np.max(std) + 1e-9)

        exploration_bonus = normalized_std * self.exploration_weight

        return base_scores + exploration_bonus
