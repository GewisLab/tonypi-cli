import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json

from .d6a_io import D6aReader


class ActionEncoder:
    """
    动作编码器: d6a → 概念空间
    降维: 18×T 维 → 4 维概念空间
    """

    CONCEPT_DIMENSIONS = ['bias_correction', 'symmetry_factor', 'step_amplitude', 'stability_margin']

    def __init__(self, base_action_path: Optional[str] = None):
        self.base_frames = None
        self.base_statistics = None

        if base_action_path:
            self.load_base(base_action_path)

    def load_base(self, d6a_path: str):
        reader = D6aReader(d6a_path)
        data = reader.read()
        self.base_frames = data['frames']
        self.base_statistics = reader.get_statistics()

    def encode(self, d6a_path: str) -> np.ndarray:
        """
        将d6a文件编码为概念向量
        """
        if self.base_frames is None:
            raise ValueError("No base action loaded. Call load_base() first.")

        reader = D6aReader(d6a_path)
        target_stats = reader.get_statistics()

        concept = self._compute_concept_from_stats(target_stats)

        return concept

    def _compute_concept_from_stats(self, stats: Dict) -> np.ndarray:
        """
        从统计数据计算概念向量
        """
        left_hip = stats.get('left_hip_mean', 500)
        right_hip = stats.get('right_hip_mean', 500)

        bias_correction = (right_hip - left_hip) / 10.0
        bias_correction = np.clip(bias_correction, -10, 10)

        left_std = stats.get('left_hip_std', 50)
        right_std = stats.get('right_hip_std', 50)
        symmetry_factor = (left_std + right_std) / (2 * 50) if (left_std + right_std) > 0 else 1.0
        symmetry_factor = np.clip(symmetry_factor, 0.8, 1.2)

        left_range = stats.get('left_hip_max', 600) - stats.get('left_hip_min', 400)
        right_range = stats.get('right_hip_max', 600) - stats.get('right_hip_min', 400)
        avg_range = (left_range + right_range) / 2
        base_range = 200
        step_amplitude = avg_range / base_range if base_range > 0 else 1.0
        step_amplitude = np.clip(step_amplitude, 0.9, 1.1)

        all_stds = [v for k, v in stats.items() if k.endswith('_std') and 'hip' not in k and 'knee' not in k]
        if all_stds:
            stability_margin = 1.0 - np.mean(all_stds) / 100.0
        else:
            stability_margin = 1.0
        stability_margin = np.clip(stability_margin, 0.95, 1.05)

        return np.array([bias_correction, symmetry_factor, step_amplitude, stability_margin])

    def encode_from_frames(self, frames: List[List[int]]) -> np.ndarray:
        """
        从帧数据编码概念向量
        """
        if self.base_statistics is None:
            raise ValueError("No base action loaded. Call load_base() first.")

        frames_array = np.array(frames)

        stats = {}
        for i, name in enumerate(['left_hip', 'left_knee', 'left_ankle',
                                    'right_hip', 'right_knee', 'right_ankle'] +
                                   ['left_arm', 'left_elbow', 'left_wrist',
                                    'right_arm', 'right_elbow', 'right_wrist',
                                    'head_pan', 'head_tilt', 'head_swing',
                                    'tail_1', 'tail_2', 'tail_3']):
            if i < frames_array.shape[1]:
                stats[f'{name}_mean'] = float(np.mean(frames_array[:, i]))
                stats[f'{name}_std'] = float(np.std(frames_array[:, i]))
                stats[f'{name}_min'] = float(np.min(frames_array[:, i]))
                stats[f'{name}_max'] = float(np.max(frames_array[:, i]))

        stats['left_hip_mean'] = float(np.mean(frames_array[:, 0]))
        stats['right_hip_mean'] = float(np.mean(frames_array[:, 3]))
        stats['hip_asymmetry'] = stats['left_hip_mean'] - stats['right_hip_mean']

        return self._compute_concept_from_stats(stats)

    def concept_to_dict(self, concept: np.ndarray) -> Dict[str, float]:
        """
        概念向量 → 字典
        """
        return {
            'bias_correction': float(concept[0]),
            'symmetry_factor': float(concept[1]),
            'step_amplitude': float(concept[2]),
            'stability_margin': float(concept[3])
        }

    def dict_to_concept(self, concept_dict: Dict[str, float]) -> np.ndarray:
        """
        字典 → 概念向量
        """
        return np.array([
            concept_dict.get('bias_correction', 0.0),
            concept_dict.get('symmetry_factor', 1.0),
            concept_dict.get('step_amplitude', 1.0),
            concept_dict.get('stability_margin', 1.0)
        ])


class ActionDecoder:
    """
    动作解码器: 概念空间 → d6a
    """

    def __init__(self, base_action_path: str):
        reader = D6aReader(base_action_path)
        data = reader.read()
        self.base_frames = data['frames']
        self.base_statistics = reader.get_statistics()
        self.encoder = ActionEncoder(base_action_path)

    def decode(self, concept_vector: np.ndarray) -> List[List[int]]:
        """
        概念向量 → 修改后的d6a帧
        """
        bias_correction = concept_vector[0]
        symmetry_factor = concept_vector[1]
        step_amplitude = concept_vector[2]
        stability_margin = concept_vector[3]

        frames = []
        base_array = np.array(self.base_frames)

        for frame in base_array:
            new_frame = []
            for j, value in enumerate(frame):
                value = float(value)

                if j == 0:
                    value = value + bias_correction * 2
                elif j == 3:
                    value = value - bias_correction * 2

                if j in [0, 1, 2, 3, 4, 5]:
                    center = 500
                    deviation = value - center
                    value = center + deviation * step_amplitude * stability_margin

                if symmetry_factor != 1.0:
                    if j < 3:
                        center = np.mean(base_array[:, j])
                        deviation = value - center
                        value = center + deviation * symmetry_factor
                    elif j >= 3 and j < 6:
                        center = np.mean(base_array[:, j])
                        deviation = value - center
                        value = center + deviation * (2.0 - symmetry_factor)

                new_frame.append(int(max(200, min(800, value))))

            frames.append(new_frame)

        return frames

    def decode_to_file(self, concept_vector: np.ndarray, output_path: str, format: str = 'binary'):
        """
        概念向量 → 直接写入d6a文件
        format: 'binary' | 'sqlite' (树莓派 HiwonderSDK 可播放)
        """
        frames = self.decode(concept_vector)

        from .d6a_io import D6aWriter
        writer = D6aWriter()
        writer.write(output_path, frames, format=format)

    def get_concept_bounds(self) -> Dict[str, Tuple[float, float]]:
        """
        获取概念空间边界
        """
        return {
            'bias_correction': (-10.0, 10.0),
            'symmetry_factor': (0.8, 1.2),
            'step_amplitude': (0.9, 1.1),
            'stability_margin': (0.95, 1.05)
        }


class ActionSpace:
    """
    动作空间管理
    """

    def __init__(self, base_action_path: str):
        self.base_action_path = base_action_path
        self.decoder = ActionDecoder(base_action_path)
        self.encoder = ActionDecoder(base_action_path).encoder

    def concept_to_d6a(self, concept_vector: np.ndarray, output_path: str, format: str = 'binary'):
        self.decoder.decode_to_file(concept_vector, output_path, format=format)

    def d6a_to_concept(self, d6a_path: str) -> np.ndarray:
        return self.encoder.encode(d6a_path)

    def sample_random(self, n: int = 1) -> np.ndarray:
        """
        随机采样概念空间
        """
        bounds = self.decoder.get_concept_bounds()

        samples = []
        for _ in range(n):
            sample = np.array([
                np.random.uniform(bounds['bias_correction'][0], bounds['bias_correction'][1]),
                np.random.uniform(bounds['symmetry_factor'][0], bounds['symmetry_factor'][1]),
                np.random.uniform(bounds['step_amplitude'][0], bounds['step_amplitude'][1]),
                np.random.uniform(bounds['stability_margin'][0], bounds['stability_margin'][1])
            ])
            samples.append(sample)

        return np.array(samples) if n > 1 else samples[0]

    def discretize(self, resolution: int = 5) -> np.ndarray:
        """
        离散化概念空间
        """
        bounds = self.decoder.get_concept_bounds()

        bias_range = np.linspace(bounds['bias_correction'][0], bounds['bias_correction'][1], 11)
        symmetry_range = np.linspace(bounds['symmetry_factor'][0], bounds['symmetry_factor'][1], 5)
        amplitude_range = np.linspace(bounds['step_amplitude'][0], bounds['step_amplitude'][1], 5)
        stability_range = np.linspace(bounds['stability_margin'][0], bounds['stability_margin'][1], 3)

        from itertools import product
        points = list(product(bias_range, symmetry_range, amplitude_range, stability_range))

        return np.array(points)

    def concept_to_dict(self, concept: np.ndarray) -> Dict[str, float]:
        return self.encoder.concept_to_dict(concept)

    def dict_to_concept(self, concept_dict: Dict[str, float]) -> np.ndarray:
        return self.encoder.dict_to_concept(concept_dict)
