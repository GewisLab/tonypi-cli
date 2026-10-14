from typing import Optional, Tuple, List, Dict
import numpy as np
from pathlib import Path

from ..core.encoder import ActionSpace
from ..models.surrogate import GaussianProcessModel, EnsembleModel, RewardComputer
from ..models.acquisition import UCB, ExpectedImprovement, ThompsonSampling
from ..feedback.interface import HumanFeedbackInterface, FeedbackMode
from ..feedback.types import HumanFeedback, OptimizationWeights
from ..optimizer.prior import PriorBuilder, PriorAwareInitializer
from ..storage.database import ExperimentDatabase
from ..storage.config import Config

# 最优动作组的唯一落盘路径 (cli/commands.py 也用它, 两边必须一致)
BEST_ACTION_PATH = ".tonypi/outputs/best_action.d6a"


class BayesianOptimizer:
    """
    贝叶斯优化器
    主优化循环
    """

    def __init__(
        self,
        action_space: ActionSpace,
        model: Optional[object] = None,
        acquisition: Optional[object] = None,
        feedback_interface: Optional[HumanFeedbackInterface] = None,
        database: Optional[ExperimentDatabase] = None,
        weights: Optional[OptimizationWeights] = None,
        prior_builder: Optional[PriorBuilder] = None
    ):
        self.action_space = action_space
        self.model = model or GaussianProcessModel()
        self.acquisition = acquisition or ExpectedImprovement()
        self.feedback_interface = feedback_interface or HumanFeedbackInterface()
        self.database = database or ExperimentDatabase()
        self.weights = weights or OptimizationWeights()
        self.prior_builder = prior_builder

        self.best_reward = -np.inf
        self.best_concept = None
        self.iteration = 0

        self.candidate_dir = Path(".tonypi/outputs/candidates")
        self.candidate_dir.mkdir(parents=True, exist_ok=True)

    def _select_acquisition(self, strategy: str):
        """选择采集函数"""
        if strategy == "ucb":
            return UCB(beta=2.0)
        elif strategy == "thompson":
            return ThompsonSampling()
        else:
            return ExpectedImprovement(epsilon=0.01)

    def propose_candidates(self, n: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成候选概念向量
        返回: (candidate_A, candidate_B)
        """
        if self.model.X_train is None or len(self.model.X_train) < 3:
            rnd = self._propose_random_candidates(n)
            return rnd[0], rnd[1] if len(rnd) > 1 else rnd[0]

        X_candidates = self.action_space.discretize(resolution=5)

        if len(X_candidates) > 500:
            indices = np.random.choice(len(X_candidates), 500, replace=False)
            X_candidates = X_candidates[indices]

        scores = self.acquisition.evaluate(X_candidates, self.model, self.best_reward)

        top_indices = np.argsort(scores)[-n:][::-1]
        candidates = X_candidates[top_indices]

        while len(candidates) < n:
            candidates = np.vstack([candidates, self._propose_random_candidates(1)[0]])

        return candidates[0], candidates[1] if n > 1 else candidates[0]

    def _propose_random_candidates(self, n: int) -> Tuple[np.ndarray, ...]:
        """生成随机候选"""
        if self.prior_builder and len(self.prior_builder.priors) > 0:
            initializer = PriorAwareInitializer(
                self.prior_builder, bounds=self.action_space.bounds)
            return tuple(initializer.get_initial_candidates(n))
        else:
            return tuple(self.action_space.sample_random(n))

    def step(self) -> Tuple[str, str, np.ndarray, np.ndarray, dict, dict]:
        """
        执行一步优化
        返回: (cand_a_path, cand_b_path, concept_a_array, concept_b_array, concept_a_dict, concept_b_dict)
        """
        concept_a, concept_b = self.propose_candidates(n=2)

        cand_a_path = str(self.candidate_dir / f"candidate_A_{self.iteration:03d}.d6a")
        cand_b_path = str(self.candidate_dir / f"candidate_B_{self.iteration:03d}.d6a")

        self.action_space.concept_to_d6a(concept_a, cand_a_path)
        self.action_space.concept_to_d6a(concept_b, cand_b_path)

        concept_a_dict = self.action_space.concept_to_dict(concept_a)
        concept_b_dict = self.action_space.concept_to_dict(concept_b)

        self.iteration += 1

        return cand_a_path, cand_b_path, concept_a, concept_b, concept_a_dict, concept_b_dict

    def update_with_feedback(self, feedback_a: HumanFeedback, feedback_b: HumanFeedback,
                             concept_a: Optional[np.ndarray] = None,
                             concept_b: Optional[np.ndarray] = None):
        """用反馈更新模型 (concept_* 直传, 避免从文件反推的误差)"""
        dim = getattr(self.action_space, 'dim', 5)
        X = self.model.X_train if self.model.X_train is not None else np.array([]).reshape(0, dim)
        y = self.model.y_train if self.model.y_train is not None else np.array([])

        pairs = [(feedback_a, concept_a), (feedback_b, concept_b)]
        for feedback, concept in pairs:
            # 优先用直传概念, 其次用反馈自带, 最后从文件反推
            cv = concept
            if cv is None and feedback.concept_vector is not None:
                cv = feedback.concept_vector
            if cv is None:
                continue
            cv = np.asarray(cv, dtype=float).ravel()
            feedback.concept_vector = cv

            reward = RewardComputer.compute_multi_objective_reward(
                rating=feedback.rating,
                direction_bias=feedback.direction_bias,
                stability=feedback.stability,
                fell_down=feedback.fell_down,
                weights=self.weights.to_dict()
            )

            if len(X) == 0:
                X = cv.reshape(1, -1)
            else:
                X = np.vstack([X, cv.reshape(1, -1)])
            y = np.append(y, reward)

            if reward > self.best_reward:
                self.best_reward = reward
                self.best_concept = cv

        if len(X) > 0:
            self.model.fit(X, y)

        self.database.add_feedback(feedback_a.to_dict())
        self.database.add_feedback(feedback_b.to_dict())

    def check_convergence(self) -> bool:
        """检查是否收敛"""
        if self.model.X_train is None or len(self.model.X_train) < 10:
            return False

        uncertainty = self.model.get_uncertainty()
        return uncertainty < 0.05

    def get_best(self) -> Tuple[Optional[np.ndarray], float]:
        """获取最优解"""
        return self.best_concept, self.best_reward

    def run(
        self,
        max_iter: int = 20,
        strategy: str = "ei",
        show_progress: bool = True
    ):
        """
        运行优化循环
        """
        self.acquisition = self._select_acquisition(strategy)

        if show_progress:
            self.feedback_interface.ui.print_status(f"开始优化 (策略: {strategy}, 最大迭代: {max_iter})")

        for i in range(max_iter):
            if show_progress:
                self.feedback_interface.ui.print_progress(i, self.best_reward, self.model.get_uncertainty())

            cand_a_path, cand_b_path, concept_a, concept_b, dict_a, dict_b = self.step()

            feedback_a, feedback_b = self.feedback_interface.get_comparison_feedback(
                Path(cand_a_path).name,
                Path(cand_b_path).name,
                dict_a,
                dict_b
            )

            self.update_with_feedback(feedback_a, feedback_b, concept_a, concept_b)

            if self.check_convergence():
                if show_progress:
                    self.feedback_interface.ui.print_status("检测到收敛, 停止优化")
                break

        if self.best_concept is not None:
            # 与 cli/commands.py 的 BEST_ACTION_PATH 一致 —— 数据库里的 path 必须能 deploy 到
            best_path = BEST_ACTION_PATH
            self.action_space.concept_to_d6a(self.best_concept, best_path)
            # 持久化最优解, 供 shell 导出/部署
            try:
                self.database.set_best_action({
                    'path': best_path,
                    'reward': float(self.best_reward),
                    'concept': self.action_space.concept_to_dict(self.best_concept),
                    'iterations': self.iteration,
                })
            except Exception:
                pass
            if show_progress:
                self.feedback_interface.ui.print_status(f"最优解已保存到: {best_path}")

        return self.best_concept, self.best_reward


class TonyPiOptimizer:
    """
    TonyPi优化器封装
    简化初始化和使用
    """

    def __init__(
        self,
        base_action_path: str,
        weights: Optional[Dict[str, float]] = None,
        strategy: str = "ei"
    ):
        self.base_action_path = base_action_path
        self.action_space = ActionSpace(base_action_path)

        config = Config.load()
        config.weights = weights or config.weights
        config.default_strategy = strategy

        self.optimizer = BayesianOptimizer(
            action_space=self.action_space,
            model=GaussianProcessModel(),
            feedback_interface=HumanFeedbackInterface(),
            weights=OptimizationWeights.from_dict(config.weights)
        )

    def optimize(
        self,
        max_iter: int = 20,
        strategy: Optional[str] = None
    ):
        """运行优化"""
        return self.optimizer.run(
            max_iter=max_iter,
            strategy=strategy or self.optimizer.acquisition.__class__.__name__.lower()
        )

    def evaluate(self, d6a_path: str, rating: int) -> float:
        """评估单个动作组"""
        reward = RewardComputer.compute_reward_from_rating(rating)
        return reward

    def compare(self, d6a_a: str, d6a_b: str, preference: str) -> Tuple[float, float]:
        """比较两个动作组"""
        reward_a, reward_b = RewardComputer.compute_reward_comparative(preference)
        return reward_a, reward_b
