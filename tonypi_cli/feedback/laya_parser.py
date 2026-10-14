"""
laya 本地反馈解析器
===================

把人类的自由文本观察 (中文/100+语言) 解析成结构化 HumanFeedback。

模型: convaiinnovations/laya (Apache 2.0, 上游 README 见 laya_models/*/README.md)
  - laya           421M ModernBERT-large 决策头 (英文, "大"模型)
  - laya-multilingual 322M mmBERT-base     (中文/100+语言)
  加载顺序: 本地 laya_models/ 目录 (git lfs 随仓库) -> HF Hub 回退。

设计要点:
  - 分层提问, 每题选项 <=6 (laya 在 >20 选项时明显掉点, 官方 README 已知限制)
    所以 21 级方向反馈被拆成: direction(3) x severity(3)
  - answer_confidence 概率门控: 低于阈值 -> needs_confirmation, CLI 追问人
  - 零样本即用 (criteria 少样本设计), 不需要微调
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .types import HumanFeedback

# 仓库根 = 本文件 feedback/../.. -> tonypi_cli/..
_MODELS_ROOT = Path(__file__).resolve().parents[2] / "laya_models"

# 门控阈值 (answer_confidence)
CONFIRM_THRESHOLD = 0.70        # 低于此值要求人类确认
HIGH_CONFIDENCE = 0.85

# score 图例 -> 语义映射
DIRECTION_MAP = {"left": -1, "straight": 0, "right": 1}
SEVERITY_LEVELS = ["轻微", "中等", "严重"]          # idx 0,1,2
SEVERITY_BIAS = {0: 2, 1: 5, 2: 9}                  # -> |direction_bias|
STABILITY_LEGEND = ["平稳", "略晃", "很晃", "站立困难或要摔倒"]
STABILITY_SCORE = {0: 0.95, 1: 0.75, 2: 0.45, 3: 0.15}
PART_CN = {
    "left_leg": "左腿", "right_leg": "右腿", "left_arm": "左臂",
    "right_arm": "右臂", "torso": "躯干", "overall": "整体",
}


def questions_single() -> Dict:
    """单动作反馈的问题集 (每题选项 <=6)"""
    return {
        "part": {
            "type": "choice",
            "instructions": "观察文本里的问题主要发生在哪个部位? 如果明确提到某部位就选它。",
            "criteria": {
                "left_leg": "左腿拖地、抬不起来、打弯、跛行",
                "right_leg": "右腿拖地、抬不起来、打弯、跛行",
                "left_arm": "左臂摆动异常、姿态怪",
                "right_arm": "右臂摆动异常、姿态怪",
                "torso": "躯干晃动、歪斜、重心不稳",
                "overall": "整体步态问题或无法归到单一肢体",
            },
        },
        "direction": {
            "type": "choice",
            "instructions": "机器人行进方向偏向哪边? 以机器人自身左右为准 (机器人前进方向的左手边=左)。",
            "criteria": {
                "left": "行走路线偏向机器人左侧 / 左偏",
                "straight": "直行, 无明显偏移",
                "right": "行走路线偏向机器人右侧 / 右偏",
            },
        },
        "severity": {
            "type": "score",
            "instructions": "方向偏移的严重程度 (如果直行可答轻微)",
            "criteria": SEVERITY_LEVELS,
        },
        "stability": {
            "type": "score",
            "instructions": "行走稳定程度",
            "criteria": STABILITY_LEGEND,
        },
        "fell_down": {
            "type": "noul",
            "instructions": "机器人是否摔倒了? (摔倒=四脚朝地或完全倒下, 晃但没倒不算)",
        },
    }


def questions_compare() -> Dict:
    """AB 比较反馈的问题集"""
    q = {
        "pick": {
            "type": "choice",
            "instructions": (
                "两个候选动作 A 和 B, 哪个更好? 只要文本夸了 A 就选 A, "
                "夸了 B 就选 B, 只有明确说两者一样好才选 same。"
            ),
            "criteria": {
                "A": "文本说 A 更好、更稳、更直, 或只批评了 B (如 B偏左/B打晃)",
                "B": "文本说 B 更好、更稳、更直, 或只批评了 A",
                "same": "文本明确说两者差不多/一样好/没有明显差别",
            },
        },
        "stability": questions_single()["stability"],
        "fell_down": questions_single()["fell_down"],
        "direction": questions_single()["direction"],
        "severity": questions_single()["severity"],
    }
    return q


@dataclass
class ParseResult:
    """laya 解析结果"""
    text: str
    answers: Dict = field(default_factory=dict)
    confidences: Dict = field(default_factory=dict)
    min_confidence: float = 1.0
    needs_confirmation: bool = False
    elapsed_ms: int = 0
    model_used: str = ""
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.answers)


class LayaFeedbackParser:
    """自然语言 -> HumanFeedback (本地 laya, 零样本)"""

    def __init__(self, prefer_local: bool = True):
        self._agents: Dict[str, object] = {}
        self.prefer_local = prefer_local
        self._last_error: Optional[str] = None

    # ---------- 模型加载 ----------
    def _resolve(self, which: str) -> str:
        """返回加载目标: 本地路径优先, 不存在则 HF repo id"""
        local = _MODELS_ROOT / which
        if local.exists() and (local / "model.safetensors").exists():
            return str(local)
        if which == "laya-multilingual":
            return "convaiinnovations/laya-multilingual"
        return "convaiinnovations/laya"

    def available(self) -> Tuple[bool, str]:
        """检查 laya 是否可用 (包 + 模型)"""
        try:
            import laya  # noqa: F401
        except ImportError:
            return False, "未安装 laya 包 (pip install laya)"
        has_local = any(
            ( _MODELS_ROOT / w / "model.safetensors").exists()
            for w in ("laya", "laya-multilingual")
        )
        if has_local:
            return True, f"本地模型: {_MODELS_ROOT}"
        return True, "本地模型缺失, 将尝试从 HuggingFace Hub 下载"

    def _agent(self, which: str):
        if which not in self._agents:
            from laya import load
            target = self._resolve(which)
            self._agents[which] = load(target)
        return self._agents[which]

    @staticmethod
    def _looks_chinese(text: str) -> bool:
        return any('一' <= ch <= '鿿' for ch in text)

    def pick_model(self, text: str) -> str:
        """中文/非拉丁 -> multilingual; 纯英文 -> english laya (421M, 更大)"""
        if self._looks_chinese(text):
            return "laya-multilingual"
        non_ascii = [ch for ch in text if ord(ch) > 127]
        if non_ascii:
            return "laya-multilingual"
        return "laya"

    # ---------- 解析 ----------
    def parse(self, text: str, mode: str = "single") -> ParseResult:
        """
        mode: 'single' | 'compare'
        返回 ParseResult (含概率门控结论)
        """
        result = ParseResult(text=text)
        text = (text or "").strip()
        if not text:
            result.error = "空文本"
            result.needs_confirmation = True
            return result

        which = self.pick_model(text)
        questions = questions_compare() if mode == "compare" else questions_single()

        t0 = time.time()
        try:
            agent = self._agent(which)
            raw = agent.predict(text, questions)
        except Exception as e:  # 模型缺失/推理失败 -> 降级
            result.error = f"laya 推理失败: {e}"
            result.needs_confirmation = True
            result.elapsed_ms = int((time.time() - t0) * 1000)
            return result

        result.elapsed_ms = int((time.time() - t0) * 1000)
        result.model_used = which
        result.answers = raw.get("answers", {}) or {}

        confs = []
        for key, ans in result.answers.items():
            c = ans.get("answer_confidence")
            if c is None:
                c = ans.get("confidence", 0.0)
            result.confidences[key] = float(c)
            confs.append(float(c))
        # fell_down 是"否"为主流的题, 其低置信不作门控 (概率接近 0/1 都算清晰)
        gated = [c for k, c in result.confidences.items() if k != "fell_down"]
        result.min_confidence = min(gated) if gated else 1.0
        result.needs_confirmation = result.min_confidence < CONFIRM_THRESHOLD
        return result

    # ---------- 结果 -> HumanFeedback ----------
    @staticmethod
    def _answer_choice(res: ParseResult, key: str, default: str = "") -> str:
        ans = res.answers.get(key) or {}
        return ans.get("choice", default)

    @staticmethod
    def _answer_score_idx(res: ParseResult, key: str, n_levels: int, default: int = 0) -> int:
        ans = res.answers.get(key) or {}
        score = ans.get("score")
        if score is None:
            probs = ans.get("probabilities") or {}
            if probs:
                try:
                    return int(max(probs, key=lambda k: float(probs[k])))
                except Exception:
                    return default
            return default
        try:
            idx = int(round(float(score)))
        except Exception:
            return default
        return max(0, min(n_levels - 1, idx))

    @staticmethod
    def _answer_noul(res: ParseResult, key: str) -> Optional[float]:
        ans = res.answers.get(key) or {}
        if "noul" in ans:
            try:
                return float(ans["noul"])
            except Exception:
                return None
        return None

    @classmethod
    def _derive_rating(cls, res: ParseResult) -> int:
        """从方向/稳定/摔倒推导 1-5 评分 (供 analyze 与多目标奖励)"""
        fell = cls._answer_noul(res, "fell_down")
        if fell is not None and fell >= 0.5:
            return 1
        stab_idx = cls._answer_score_idx(res, "stability", 4, default=1)
        dir_choice = cls._answer_choice(res, "direction", "straight")
        sev_idx = cls._answer_score_idx(res, "severity", 3, default=0)

        rating = {0: 5, 1: 4, 2: 3, 3: 2}[stab_idx]
        if dir_choice != "straight":
            rating -= sev_idx  # 越偏越降
        if stab_idx == 0 and dir_choice == "straight":
            rating = 5
        return max(1, min(5, rating))

    @classmethod
    def to_feedback(cls, action_id: str, res: ParseResult, source: str = "laya") -> HumanFeedback:
        """解析结果 -> HumanFeedback (含推导评分)"""
        fb = HumanFeedback(action_id=action_id)
        if not res.ok:
            fb.notes = f"[{source}] 解析失败: {res.error} | 原文: {res.text}"
            return fb

        # 方向: direction x severity -> -10..+10
        dir_choice = cls._answer_choice(res, "direction", "straight")
        sev_idx = cls._answer_score_idx(res, "severity", 3, default=1)
        sign = DIRECTION_MAP.get(dir_choice, 0)
        fb.direction_bias = sign * SEVERITY_BIAS[sev_idx] if sign != 0 else 0

        # 稳定
        stab_idx = cls._answer_score_idx(res, "stability", 4, default=1)
        fb.stability = STABILITY_SCORE[stab_idx]

        # 摔倒 (阈值 0.95: "差点摔/晃但没倒" 不算真摔倒; 0.7-0.95 记疑似到 notes)
        fell = cls._answer_noul(res, "fell_down")
        fb.fell_down = bool(fell is not None and fell >= 0.95)

        # 评分
        fb.rating = cls._derive_rating(res)

        # 部位与元信息进 notes
        part = cls._answer_choice(res, "part", "")
        conf_bits = ", ".join(f"{k}={v:.2f}" for k, v in res.confidences.items())
        fb.notes = (
            f"[{source}] {res.text} | 部位={PART_CN.get(part, part or '?')} "
            f"| 置信[{conf_bits}]"
        )
        if fell is not None and 0.7 <= fell < 0.95:
            fb.notes += f" | 疑似摔倒(p={fell:.2f},未计摔倒)"
        return fb

    @classmethod
    def to_comparison(cls, res: ParseResult) -> str:
        """compare 模式 -> preference 字符串 'A' | 'B' | 'same'"""
        pick = cls._answer_choice(res, "pick", "same")
        return {"A": "A", "B": "B"}.get(pick, "same")

    # ---------- 展示 ----------
    @staticmethod
    def format_result(res: ParseResult) -> str:
        if not res.ok:
            return f"[laya 失败] {res.error}"
        lines = [f"laya 解析 ({res.model_used}, {res.elapsed_ms}ms):"]
        for key, ans in res.answers.items():
            if "choice" in ans:
                val = f"{ans['choice']} (p={res.confidences.get(key, 0):.2f})"
            elif "score" in ans:
                legend = ans.get("legend", {})
                idx = int(round(float(ans["score"])))
                val = f"{idx}:{legend.get(str(idx), '?')} (p={res.confidences.get(key, 0):.2f})"
            elif "noul" in ans:
                val = f"P(yes)={ans['noul']:.2f}"
            else:
                val = str(ans)
            lines.append(f"  {key}: {val}")
        flag = "  ⚠ 置信度低, 需人工确认" if res.needs_confirmation else "  ✓ 置信度足够, 自动入库"
        lines.append(flag)
        return "\n".join(lines)
