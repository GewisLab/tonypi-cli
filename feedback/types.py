from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List
from enum import Enum


DIRECTION_BIAS_LEVELS = [
    '偏左10(严重左偏)', '偏左9', '偏左8', '偏左7', '偏左6',
    '偏左5', '偏左4', '偏左3', '偏左2', '偏左1(轻微左偏)',
    '直行',
    '偏右1(轻微右偏)', '偏右2', '偏右3', '偏右4', '偏右5',
    '偏右6', '偏右7', '偏右8', '偏右9', '偏右10(严重右偏)'
]

DIRECTION_BIAS_TO_INT = {label: i - 10 for i, label in enumerate(DIRECTION_BIAS_LEVELS)}
INT_TO_DIRECTION_BIAS = {i - 10: label for i, label in enumerate(DIRECTION_BIAS_LEVELS)}


@dataclass
class HumanFeedback:
    """人类反馈数据结构"""
    action_id: str
    timestamp: datetime = field(default_factory=datetime.now)

    concept_vector: Optional['np.ndarray'] = None
    rating: Optional[int] = None
    preference: Optional[str] = None
    direction_bias: Optional[int] = None
    stability: Optional[float] = None
    fell_down: bool = False
    weight_adjustment: Optional[float] = None
    notes: Optional[str] = None

    def to_dict(self) -> dict:
        result = {
            'action_id': self.action_id,
            'timestamp': self.timestamp.isoformat(),
            'rating': self.rating,
            'preference': self.preference,
            'direction_bias': self.direction_bias,
            'stability': self.stability,
            'fell_down': self.fell_down,
            'weight_adjustment': self.weight_adjustment,
            'notes': self.notes
        }
        if self.concept_vector is not None:
            import numpy as np
            result['concept_vector'] = self.concept_vector.tolist() if isinstance(self.concept_vector, np.ndarray) else list(self.concept_vector)
        return result

    @classmethod
    def from_dict(cls, data: dict) -> 'HumanFeedback':
        data = data.copy()
        if 'timestamp' in data and isinstance(data['timestamp'], str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        if 'concept_vector' in data and data['concept_vector'] is not None:
            import numpy as np
            data['concept_vector'] = np.array(data['concept_vector'])
        return cls(**data)


class FeedbackMode(Enum):
    RATING = "rating"
    COMPARISON = "comparison"
    DIRECTION = "direction"
    WEIGHT = "weight"


@dataclass
class OptimizationWeights:
    """优化目标权重"""
    stability: float = 0.5
    straightness: float = 0.3
    speed: float = 0.2

    def to_dict(self) -> dict:
        return {
            'stability': self.stability,
            'straightness': self.straightness,
            'speed': self.speed
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'OptimizationWeights':
        return cls(
            stability=data.get('stability', 0.5),
            straightness=data.get('straightness', 0.3),
            speed=data.get('speed', 0.2)
        )

    def validate(self) -> bool:
        total = self.stability + self.straightness + self.speed
        return 0.99 <= total <= 1.01
