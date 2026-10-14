from abc import ABC, abstractmethod
from typing import Tuple, Optional, List
import numpy as np


class SurrogateModel(ABC):
    """
    代理模型基类
    用简单模型拟合"人类反馈 → 奖励"的复杂函数
    """

    def __init__(self):
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray):
        """从人类反馈学习"""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测奖励"""
        pass

    @abstractmethod
    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """预测+不确定性"""
        pass

    def add_observation(self, x: np.ndarray, y: float):
        """添加新的观测点"""
        x = np.array(x).reshape(1, -1)

        if self.X_train is None:
            self.X_train = x
            self.y_train = np.array([y])
        else:
            self.X_train = np.vstack([self.X_train, x])
            self.y_train = np.append(self.y_train, y)

    def get_observations(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取所有观测"""
        return self.X_train, self.y_train

    def clear(self):
        """清空所有观测"""
        self.X_train = None
        self.y_train = None

    def get_uncertainty(self) -> float:
        """获取模型总体不确定性"""
        if self.X_train is None or len(self.X_train) < 2:
            return 1.0
        return float(np.std(self.y_train))


class GaussianProcessModel(SurrogateModel):
    """
    高斯过程模型
    优点: 小样本友好, 有不确定性估计
    """

    def __init__(self, kernel_type: str = 'rbf', noise: float = 0.1):
        super().__init__()
        self.kernel_type = kernel_type
        self.noise = noise
        self.model = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        """训练高斯过程模型"""
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel

        if len(X) == 0:
            return

        X = np.array(X)
        y = np.array(y)

        if len(X.shape) == 1:
            X = X.reshape(-1, 1)

        if self.kernel_type == 'rbf':
            kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
        elif self.kernel_type == 'matern':
            kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5)
        else:
            kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)

        self.model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=self.noise ** 2,
            normalize_y=True,
            n_restarts_optimizer=2
        )

        self.model.fit(X, y)
        self.X_train = X
        self.y_train = y
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        if not self._fitted:
            return np.zeros(len(X))

        X = np.array(X)
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)

        mean, _ = self.model.predict(X, return_std=True)
        return mean

    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """预测+不确定性"""
        if not self._fitted:
            return np.zeros(len(X)), np.ones(len(X))

        X = np.array(X)
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)

        mean, std = self.model.predict(X, return_std=True)
        return mean, std


class EnsembleModel(SurrogateModel):
    """
    集成模型 - 应对小样本
    多个模型投票, 取均值和方差
    """

    def __init__(self, n_models: int = 3):
        super().__init__()
        self.n_models = n_models
        self.models = [
            GaussianProcessModel(kernel_type='rbf'),
            GaussianProcessModel(kernel_type='matern'),
            GaussianProcessModel(kernel_type='rbf'),
        ]
        self.models[2].noise = 0.2

    def fit(self, X: np.ndarray, y: np.ndarray):
        """训练所有子模型"""
        for model in self.models:
            model.fit(X, y)
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """集成预测"""
        if self.X_train is None or len(self.X_train) == 0:
            return np.zeros(len(X)), np.ones(len(X))

        X = np.array(X)
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)

        all_preds = []
        for model in self.models:
            pred = model.predict(X)
            all_preds.append(pred)

        all_preds = np.array(all_preds)

        mean = np.mean(all_preds, axis=0)
        std = np.std(all_preds, axis=0)

        return mean, std

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, _ = self.predict_with_uncertainty(X)
        return mean


class RewardComputer:
    """
    奖励函数计算器
    将人类反馈转换为数值奖励
    """

    @staticmethod
    def compute_reward_from_rating(rating: int) -> float:
        """绝对评分 → 奖励 (1-5 → 0-1)"""
        return (rating - 1) / 4.0

    @staticmethod
    def compute_reward_from_direction(direction_bias: int) -> float:
        """
        方向反馈 → 奖励
        direction_bias: -10 (偏左10) 到 +10 (偏右10)
        奖励: 0 (最差) 到 1 (最好/直行)
        """
        abs_bias = abs(direction_bias)
        if abs_bias == 0:
            return 1.0
        elif abs_bias <= 2:
            return 0.9
        elif abs_bias <= 4:
            return 0.7
        elif abs_bias <= 6:
            return 0.5
        elif abs_bias <= 8:
            return 0.3
        else:
            return 0.1

    @staticmethod
    def compute_reward_comparative(preference: str) -> Tuple[float, float]:
        """
        比较反馈 → 奖励
        Bradley-Terry 风格
        """
        if preference == 'A':
            return 0.6, 0.4
        elif preference == 'B':
            return 0.4, 0.6
        else:
            return 0.5, 0.5

    @staticmethod
    def compute_multi_objective_reward(
        rating: Optional[int] = None,
        direction_bias: Optional[int] = None,
        stability: Optional[float] = None,
        fell_down: bool = False,
        weights: Optional[dict] = None
    ) -> float:
        """
        多目标综合奖励

        支持的权重键 (默认 0.3/0.4/0.3):
          rating       评分分量
          straightness 直线度分量
          stability    稳定性分量
        OptimizationWeights 的 stability/straightness 可覆盖对应键;
        未知键 (如 speed, 暂无信号来源) 忽略。
        fell_down=True 时直接重罚 (摔倒一票否决)
        """
        merged = {'rating': 0.3, 'straightness': 0.4, 'stability': 0.3}
        if weights:
            for k in merged:
                if k in weights:
                    try:
                        merged[k] = float(weights[k])
                    except (TypeError, ValueError):
                        pass

        total = sum(merged.values()) or 1.0
        w = {k: v / total for k, v in merged.items()}

        reward = 0.0

        if rating is not None:
            reward += w['rating'] * RewardComputer.compute_reward_from_rating(rating)

        if direction_bias is not None:
            reward += w['straightness'] * RewardComputer.compute_reward_from_direction(direction_bias)

        if stability is not None:
            reward += w['stability'] * stability

        if fell_down:
            reward = min(reward, 0.05)

        return reward
