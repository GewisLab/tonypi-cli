from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime
import json
import os
import tempfile
import time
from contextlib import contextmanager


@contextmanager
def _lock(db_path: Path, timeout: float = 10.0, poll: float = 0.02):
    """跨平台排他锁 (Windows msvcrt / POSIX fcntl)。

    防止两个 tonypi 进程 (如 shell 优化中 + 另开终端 tonypi chat) 同时 save()
    时后写者覆盖先写者的 feedback_history。
    """
    lock_path = db_path.with_name(db_path.name + '.lock')
    handle = None
    deadline = time.time() + timeout
    try:
        while True:
            try:
                handle = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                break
            except FileExistsError:
                if time.time() > deadline:
                    # 锁超时: 不阻塞用户 (可能是上次崩了留下的死锁文件)
                    break
                time.sleep(poll)
        if handle is not None:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        if handle is not None:
            try:
                if os.name == 'nt':
                    import msvcrt
                    os.lseek(handle, 0, 0)
                    msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(handle)
            try:
                os.remove(lock_path)
            except OSError:
                pass


class ExperimentDatabase:
    """
    实验数据库
    管理所有历史实验记录

    并发/崩溃安全:
      - save() 先写临时文件再 os.replace (原子), 断电不会留下半个 json
      - save() 持锁, 并把磁盘上别人刚追加的记录合并回来 (两个 tonypi 进程同时跑不丢反馈)
      - _load() 容错: 坏 json 备份成 .corrupt 后重建, 不再让所有命令一起崩
    """

    def __init__(self, db_path: str = ".tonypi/database.json"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    def _load(self) -> Dict:
        """加载数据库; 文件损坏时备份并重建空库 (不让整个 CLI 瘫掉)"""
        if not self.db_path.exists():
            return self._create_empty()
        try:
            with open(self.db_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("JSON 顶层不是对象")
            # 兼容缺字段的旧库
            for key in ('experiments', 'feedback_history'):
                if not isinstance(data.get(key), list):
                    data[key] = []
            return data
        except (json.JSONDecodeError, ValueError, OSError) as e:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            bad = self.db_path.with_name(f"{self.db_path.name}.corrupt-{stamp}")
            try:
                os.replace(self.db_path, bad)
            except OSError:
                pass
            print(f"⚠ 数据库损坏, 已备份到 {bad} 并重建空库 (原因: {e})")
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

    def _merge_from_disk(self, key: str) -> int:
        """把磁盘上 self.data 里没有的记录取回来 (按 timestamp 去重), 返回并入条数"""
        if not self.db_path.exists():
            return 0
        try:
            with open(self.db_path, 'r', encoding='utf-8') as f:
                disk = json.load(f)
        except (json.JSONDecodeError, ValueError, OSError):
            return 0
        if not isinstance(disk, dict) or not isinstance(disk.get(key), list):
            return 0
        mine = self.data.setdefault(key, [])
        seen = {r.get('timestamp') for r in mine if isinstance(r, dict) and r.get('timestamp')}
        added = 0
        for rec in disk[key]:
            if not isinstance(rec, dict):
                continue
            ts = rec.get('timestamp')
            if ts and ts in seen:
                continue
            mine.append(rec)
            if ts:
                seen.add(ts)
            added += 1
        if added:
            mine.sort(key=lambda r: str(r.get('timestamp') or ''))
        return added

    def save(self):
        """保存数据库 (原子写 + 合并其他进程刚写入的记录)"""
        with _lock(self.db_path):
            self._merge_from_disk('feedback_history')
            self._merge_from_disk('experiments')
            fd, tmp = tempfile.mkstemp(dir=str(self.db_path.parent),
                                       prefix=self.db_path.name, suffix='.tmp')
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    json.dump(self.data, f, indent=2, ensure_ascii=False)
                os.replace(tmp, self.db_path)          # 同分区原子替换
            except BaseException:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise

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
        """清空数据库

        必须先删文件再 save(): save() 会先 _merge_from_disk() 把磁盘上
        "别人刚追加的记录" 取回来 —— 不清文件的话, 这里刚重置的 data 会被
        磁盘里的旧记录原样合并回来, clear() 就变成 no-op 了。
        """
        self.data = self._create_empty()
        try:
            self.db_path.unlink()
        except OSError:
            pass
        self.save()

    def export(self, output_path: str):
        """导出数据库"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def import_data(self, input_path: str):
        """导入数据库"""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict) or 'experiments' not in data:
            raise ValueError("导入文件缺少 'experiments' 字段")
        # 合并进现有数据, 不是整体覆盖 —— 避免导入把本次会话的记录抹掉
        for rec in data.get('experiments', []):
            self.data['experiments'].append(rec)
        added = 0
        seen = {r.get('timestamp') for r in self.data['feedback_history']
                if isinstance(r, dict) and r.get('timestamp')}
        for rec in data.get('feedback_history', []):
            ts = rec.get('timestamp') if isinstance(rec, dict) else None
            if ts and ts in seen:
                continue
            self.data['feedback_history'].append(rec)
            if ts:
                seen.add(ts)
            added += 1
        if data.get('best_action'):
            self.data['best_action'] = data['best_action']
        self.save()
        return {'experiments': len(data.get('experiments', [])), 'feedback': added}

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            'total_experiments': len(self.data['experiments']),
            'total_feedback': len(self.data['feedback_history']),
            'has_best': self.data.get('best_action') is not None,
            'created_at': self.data.get('created_at'),
            'last_updated': self.data['feedback_history'][-1]['timestamp'] if self.data['feedback_history'] else None
        }
