"""
云端 LLM API 集成 (laya 优先, 云端兜底)
========================================

分工:
  - laya (本地, 毫秒级): 高频结构化解析, 主通道
  - 云端 LLM (可选):  1) laya 置信度低时复核/兜底
                      2) 生成调机分析报告 (analyze --report)
                      3) 复杂、模糊、多事件的长文本解析

配置 (环境变量, 或项目根 .env 文件 —— .env 已在 .gitignore 中):
  TONYPI_LLM_API_KEY   必填才启用 (如 sk-xxx / 中转站 key)
  TONYPI_LLM_BASE_URL  默认 https://api.openai.com/v1  (任何 OpenAI 兼容网关均可)
  TONYPI_LLM_MODEL     默认 gpt-4o-mini
  TONYPI_LLM_TIMEOUT   默认 30 秒

无 key 时全部自动降级为纯本地 laya 路径, 不报错。
"""
from __future__ import annotations

import json
import os
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT = 30

_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _load_dotenv() -> None:
    """极简 .env 读取 (只读未设置的变量, 不覆盖已有环境)"""
    if not _ENV_PATH.exists():
        return
    try:
        for line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


class CloudLLM:
    """OpenAI 兼容 Chat Completions 客户端 (标准库实现, 零额外依赖)"""

    def __init__(self, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, model: Optional[str] = None):
        _load_dotenv()
        self.api_key = api_key or os.environ.get("TONYPI_LLM_API_KEY", "").strip()
        self.base_url = (base_url or os.environ.get(
            "TONYPI_LLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.model = model or os.environ.get("TONYPI_LLM_MODEL", DEFAULT_MODEL)
        try:
            self.timeout = float(os.environ.get("TONYPI_LLM_TIMEOUT", DEFAULT_TIMEOUT))
        except ValueError:
            self.timeout = DEFAULT_TIMEOUT

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def status(self) -> str:
        if not self.available:
            return "云端 LLM: 未配置 (设置 TONYPI_LLM_API_KEY 后启用, 纯本地模式可用)"
        return f"云端 LLM: {self.model} @ {self.base_url}"

    def chat(self, system: str, user: str, temperature: float = 0.1) -> str:
        if not self.available:
            raise RuntimeError("云端 LLM 未配置")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    # ---------- 反馈解析兜底 ----------
    _PARSE_SYSTEM = (
        "你是机器人调机助手。把人类对双足机器人行走表现的中文观察, "
        "解析成严格 JSON (不要 markdown 代码块)。schema: "
        '{"part":"left_leg|right_leg|left_arm|right_arm|torso|overall",'
        '"direction":"left|straight|right",'
        '"severity":0-2,           # 轻微0/中等1/严重2 (仅当direction非straight有意义)'
        '"stability":0-3,          # 平稳0/略晃1/很晃2/站立困难3'
        '"fell_down":true|false,   # 摔倒=完全倒下, 晃但没倒=false'
        '"pick":"A|B|same",        # 仅比较模式: 哪个候选更好'
        '"rating":1-5,             # 综合评分'
        '中文左右以机器人自身行进方向为准。只输出 JSON。'
    )

    def parse_feedback(self, text: str, mode: str = "single") -> Optional[Dict]:
        """解析自然语言反馈 -> 与 laya 同构的 answers dict; 失败返回 None"""
        if not self.available:
            return None
        user = f"模式: {mode}\n观察文本: {text}"
        try:
            out = self.chat(self._PARSE_SYSTEM, user)
        except Exception:
            return None
        # 容错提取 JSON
        out = out.strip()
        if out.startswith("```"):
            out = out.strip("`")
            if out.startswith("json"):
                out = out[4:]
        start, end = out.find("{"), out.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(out[start:end + 1])
        except json.JSONDecodeError:
            return None

        # 归一化为 laya answers 结构 (choice/score/noul)
        # 整段包 try: LLM 可能返回 null / "1.5" / 中文词, int() 一炸就整条作废
        try:
            answers: Dict[str, Dict] = {}
            if "pick" in obj and mode == "compare":
                answers["pick"] = {"type": "choice", "choice": str(obj["pick"]).upper()
                                   if str(obj["pick"]).upper() in ("A", "B") else "same",
                                   "answer_confidence": 0.9}
            if "part" in obj:
                answers["part"] = {"type": "choice", "choice": str(obj["part"]),
                                   "answer_confidence": 0.9}
            if "direction" in obj:
                answers["direction"] = {"type": "choice",
                                        "choice": str(obj.get("direction", "straight")),
                                        "answer_confidence": 0.9}
            for key, legend in (("severity", {"0": "轻微", "1": "中等", "2": "严重"}),
                                ("stability", {"0": "平稳", "1": "略晃", "2": "很晃",
                                               "3": "站立困难或要摔倒"})):
                if key not in obj:
                    continue
                try:
                    answers[key] = {"type": "score",
                                    "score": float(int(float(obj[key]))),
                                    "legend": legend,
                                    "answer_confidence": 0.9}
                except (TypeError, ValueError):
                    # 单个字段坏掉只丢该字段, 其余仍可用
                    continue
            if "fell_down" in obj:
                answers["fell_down"] = {"type": "noul",
                                        "noul": 1.0 if obj["fell_down"] else 0.0,
                                        "answer_confidence": 0.9}
        except Exception:
            return None

        return {"answers": answers, "model": self.model, "source": "cloud"}

    # ---------- 调机报告 ----------
    def build_report(self, stats: Dict, history: List[Dict],
                     best: Optional[Dict] = None) -> Optional[str]:
        """生成人类可读调机报告 (无 key 返回 None)"""
        if not self.available:
            return None
        compact = []
        for fb in history[-20:]:
            compact.append({
                "file": Path(str(fb.get("action_id", ""))).name,
                "rating": fb.get("rating"),
                "dir": fb.get("direction_bias"),
                "stab": fb.get("stability"),
                "fell": fb.get("fell_down"),
                "note": (fb.get("notes") or "")[:120],
            })
        user = (
            f"统计: {json.dumps(stats, ensure_ascii=False)}\n"
            f"最优: {json.dumps(best, ensure_ascii=False) if best else '无'}\n"
            f"最近反馈: {json.dumps(compact, ensure_ascii=False)}\n"
            "请输出简洁中文调机报告: 1)当前状态 2)主要问题 3)下一步建议 (给具体概念参数方向, "
            "如 bias_correction 调大/调小)。150字以内。"
        )
        try:
            return self.chat(
                "你是双足机器人 TonyPi 的调机专家, 输出精炼的中文报告。",
                user, temperature=0.3,
            )
        except Exception:
            return None


def wrap_as_laya_result(cloud_answers: Dict) -> "object":
    """云端结果包装成 laya ParseResult-like 对象 (供统一 to_feedback)"""
    from .laya_parser import ParseResult
    res = ParseResult(text="(cloud)")
    res.answers = cloud_answers.get("answers", {})
    res.model_used = str(cloud_answers.get("model", "cloud"))
    confs = []
    for k, a in res.answers.items():
        c = float(a.get("answer_confidence", 0.9))
        res.confidences[k] = c
        if k != "fell_down":
            confs.append(c)
    res.min_confidence = min(confs) if confs else 1.0
    res.needs_confirmation = False
    res.elapsed_ms = 0
    return res
