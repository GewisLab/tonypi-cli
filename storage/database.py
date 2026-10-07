from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime
import json
import shutil


class ExperimentDatabase:
    """
    实验数据库
    管理所有历史实验记录
    """

    def __init__(self, db_path: str = ".tonypi/database.json"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> Dict:
        """加载数据库"""
        if self.db_path.exists():
            with open(self.db_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return self._create_empty()

    def _create_empty(self) -> Dict:
        """创建空数据库"""
        return {
            'version': '1.0',
            'created_at': datetime.now().isoformat(),
            'experiments': [],
            'feedback_history': [],
            'best_action': None,
            'model_state': None
        }

    def save(self):
        """保存数据库"""
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def add_experiment(self, experiment: Dict):
        """添加实验记录"""
        experiment['id'] = f"exp_{len(self.data['experiments']) + 1:03d}"
        experiment['timestamp'] = datetime.now().isoformat()
        self.data['experiments'].append(experiment)
        self.save()

    def add_feedback(self, feedback: Dict):
        """添加反馈记录"""
        feedback['timestamp'] = datetime.now().isoformat()
        self.data['feedback_history'].append(feedback)
        self.save()

    def get_experiments(self) -> List[Dict]:
        """获取所有实验"""
        return self.data['experiments']

    def get_feedback_history(self) -> List[Dict]:
        """获取反馈历史"""
        return self.data['feedback_history']

    def get_best_action(self) -> Optional[Dict]:
        """获取最优动作"""
        return self.data.get('best_action')

    def set_best_action(self, action: Dict):
        """设置最优动作"""
        self.data['best_action'] = action
        self.save()

    def update_model_state(self, model_state: Dict):
        """更新模型状态"""
        self.data['model_state'] = model_state
        self.save()

    def get_model_state(self) -> Optional[Dict]:
        """获取模型状态"""
        return self.data.get('model_state')

    def clear(self):
        """清空数据库"""
        self.data = self._create_empty()
        self.save()

    def export(self, output_path: str):
        """导出数据库"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def import_data(self, input_path: str):
        """导入数据库"""
        with open(input_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.save()

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            'total_experiments': len(self.data['experiments']),
            'total_feedback': len(self.data['feedback_history']),
            'has_best': self.data.get('best_action') is not None,
            'created_at': self.data.get('created_at'),
            'last_updated': self.data['feedback_history'][-1]['timestamp'] if self.data['feedback_history'] else None
        }
