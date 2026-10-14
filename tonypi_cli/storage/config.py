from dataclasses import dataclass, field
from typing import Optional, Dict, List
from pathlib import Path
import yaml


@dataclass
class Config:
    """配置类"""
    version: str = "1.0"
    base_action: Optional[str] = None
    robot_id: Optional[str] = None      # 机器人编号 (多台个体差异标定时区分数据)
    output_dir: str = ".tonypi/outputs"
    priors_dir: str = ".tonypi/priors"
    database_path: str = ".tonypi/database.json"

    default_strategy: str = "ei"
    default_max_iter: int = 20
    convergence_threshold: float = 0.01

    weights: Dict[str, float] = field(default_factory=lambda: {
        'stability': 0.5,
        'straightness': 0.3,
        'speed': 0.2
    })

    acquisition_beta: float = 2.0
    acquisition_epsilon: float = 0.01

    random_seed: Optional[int] = None

    def save(self, path: str = ".tonypi/config.yaml"):
        """保存配置"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)

    @classmethod
    def load(cls, path: str = ".tonypi/config.yaml") -> 'Config':
        """加载配置"""
        if not Path(path).exists():
            return cls()

        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}

        return cls(**data)

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'version': self.version,
            'base_action': self.base_action,
            'robot_id': self.robot_id,
            'output_dir': self.output_dir,
            'priors_dir': self.priors_dir,
            'database_path': self.database_path,
            'default_strategy': self.default_strategy,
            'default_max_iter': self.default_max_iter,
            'convergence_threshold': self.convergence_threshold,
            'weights': self.weights,
            'acquisition_beta': self.acquisition_beta,
            'acquisition_epsilon': self.acquisition_epsilon,
            'random_seed': self.random_seed
        }

    def validate_weights(self) -> bool:
        """验证权重"""
        total = sum(self.weights.values())
        return 0.99 <= total <= 1.01
