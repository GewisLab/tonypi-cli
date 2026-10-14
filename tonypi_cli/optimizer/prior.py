from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import json

from ..core.d6a_io import D6aReader
from ..core.encoder import ActionEncoder, CONCEPT_DIMENSIONS, concept_bounds


class PriorBuilder:
    """
    先验知识构建器
    从现有d6a文件提取偏移模式
    """

    def __init__(self):
        self.priors = []
        self.weighted_priors = {}

    def scan_directory(self, directory: str, recursive: bool = True) -> List[Dict]:
        """
        扫描目录中的所有d6a文件
        """
        d6a_dir = Path(directory)
        if not d6a_dir.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        pattern = "**/*.d6a" if recursive else "*.d6a"
        d6a_files = list(d6a_dir.glob(pattern))

        results = []
        for d6a_file in d6a_files:
            try:
                prior = self.extract_prior(d6a_file)
                results.append(prior)
            except Exception as e:
                print(f"Warning: Failed to process {d6a_file}: {e}")
                continue

        self.priors = results
        return results

    def extract_prior(self, d6a_path: str) -> Dict:
        """
        从单个d6a文件提取先验
        """
        reader = D6aReader(d6a_path)
        data = reader.read()
        stats = reader.get_statistics()

        encoder = ActionEncoder()
        encoder.base_statistics = stats
        encoder.base_frames = data['frames']

        frames_array = np.array(data['frames'])

        prior = {
            'file_path': str(d6a_path),
            'file_name': Path(d6a_path).name,
            'frame_count': len(data['frames']),
            'features': {
                'left_hip_mean': stats.get('left_hip_mean', 500),
                'right_hip_mean': stats.get('right_hip_mean', 500),
                'hip_asymmetry': stats.get('hip_asymmetry', 0),
                'left_hip_std': stats.get('left_hip_std', 50),
                'right_hip_std': stats.get('right_hip_std', 50),
            },
            'bias_estimate': stats.get('hip_asymmetry', 0) / 2.0,
            'weight': 1.0,
            'human_label': None
        }

        return prior

    def set_weight(self, d6a_path: str, weight: float):
        """
        设置某个d6a的权重
        """
        for prior in self.priors:
            if prior['file_path'] == d6a_path or prior['file_name'] == Path(d6a_path).name:
                prior['weight'] = weight
                self.weighted_priors[d6a_path] = weight
                break

    def label_prior(self, d6a_path: str, label: str):
        """
        标注d6a的质量 (good/bad/average)
        """
        for prior in self.priors:
            if prior['file_path'] == d6a_path or prior['file_name'] == Path(d6a_path).name:
                prior['human_label'] = label
                if label == 'good':
                    prior['weight'] = 1.5
                elif label == 'bad':
                    prior['weight'] = 0.5
                else:
                    prior['weight'] = 1.0
                break

    def get_prior_statistics(self) -> Dict:
        """
        获取先验统计信息
        """
        if not self.priors:
            return {
                'count': 0,
                'bias_mean': 0.0,
                'bias_std': 0.0,
                'weighted_bias_mean': 0.0,
                'min_bias': 0.0,
                'max_bias': 0.0
            }

        biases = [p['bias_estimate'] for p in self.priors]
        weights = [p['weight'] for p in self.priors]

        weighted_biases = [b * w for b, w in zip(biases, weights)]
        total_weight = sum(weights)

        return {
            'count': len(self.priors),
            'bias_mean': float(np.mean(biases)),
            'bias_std': float(np.std(biases)) if len(biases) > 1 else 0.0,
            'weighted_bias_mean': float(sum(weighted_biases) / total_weight) if total_weight > 0 else 0.0,
            'min_bias': float(min(biases)),
            'max_bias': float(max(biases))
        }

    def get_prior_as_array(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取先验数据 (用于初始化模型)
        返回: (bias_values, weights)
        """
        if not self.priors:
            return np.array([]), np.array([])

        biases = np.array([p['bias_estimate'] for p in self.priors])
        weights = np.array([p['weight'] for p in self.priors])

        return biases, weights

    def build_mean_prior(self) -> float:
        """
        构建平均偏移先验
        """
        if not self.priors:
            return 0.0

        biases = [p['bias_estimate'] * p['weight'] for p in self.priors]
        total_weight = sum(p['weight'] for p in self.priors)

        return sum(biases) / total_weight if total_weight > 0 else 0.0

    def save(self, output_path: str):
        """
        保存先验到文件
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                'priors': self.priors,
                'weighted_priors': self.weighted_priors,
                'statistics': self.get_prior_statistics()
            }, f, indent=2, ensure_ascii=False)

    def load(self, input_path: str):
        """
        从文件加载先验
        """
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.priors = data.get('priors', [])
        self.weighted_priors = data.get('weighted_priors', {})


class PriorAwareInitializer:
    """
    先验感知初始化器
    用于在优化开始时提供好的初始点
    """

    def __init__(self, prior_builder: PriorBuilder,
                 bounds: Optional[Dict[str, Tuple[float, float]]] = None):
        """
        bounds : 概念边界。**不传就用全局静态默认** —— 但 bias_correction 的
        真实边界是随基准动作 hip_asymmetry 变的 (core/encoder.concept_bounds),
        所以有基准动作的调用方应当传 action_space.bounds, 否则这里吐出的
            候选会落在 runner 的合法范围外被 validate_concept 拒掉。
        """
        self.prior_builder = prior_builder
        self.bounds = dict(bounds) if bounds else concept_bounds(0.0)

    def get_initial_candidates(self, n: int = 3) -> np.ndarray:
        """
        生成基于先验的初始候选点 (5 维概念空间)
        """
        candidates = []
        bias_mean = float(np.clip(self.prior_builder.build_mean_prior(),
                                  *self.bounds['bias_correction']))

        # 第一个: 先验均值 + 中性其余维
        candidates.append(np.array([bias_mean, 1.0, 1.0, 1.0, 1.0]))

        for i in range(n - 1):
            sample = np.array([
                np.random.uniform(lo, hi)
                for lo, hi in (self.bounds[d] for d in CONCEPT_DIMENSIONS)
            ])
            candidates.append(sample)

        return np.array(candidates)
