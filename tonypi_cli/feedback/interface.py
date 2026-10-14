import sys
from typing import Optional, Tuple, List
from pathlib import Path

try:
    from rich.console import Console
    from rich.table import Table
    from rich.prompt import Prompt, Confirm
    from rich.panel import Panel
    from rich import print as rprint
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from .types import HumanFeedback, DIRECTION_BIAS_LEVELS, FeedbackMode, OptimizationWeights


class CLIUI:
    """CLI用户界面"""

    def __init__(self):
        self.console = Console() if HAS_RICH else None

    def print_banner(self):
        """打印品牌Banner"""
        banner = """
[bold cyan]╭─────────────────────────────────────────────────────────────────╮[/bold cyan]
[bold cyan]│[/bold cyan]  [bold white]Gewis Lab - TonyPi IL[/bold white]                               [bold cyan]│[/bold cyan]
[bold cyan]│[/bold cyan]  [dim]Interactive Learning CLI for TonyPi Robot[/dim]                [bold cyan]│[/bold cyan]
[bold cyan]╰─────────────────────────────────────────────────────────────────╯[/bold cyan]
        """
        if self.console:
            self.console.print(banner)
        else:
            print("=" * 60)
            print("  Gewis Lab - TonyPi IL")
            print("  Interactive Learning CLI for TonyPi Robot")
            print("=" * 60)

    def print_status(self, message: str, style: str = "info"):
        """打印状态消息"""
        if self.console:
            if style == "success":
                self.console.print(f"[green]✓ {message}[/green]")
            elif style == "error":
                self.console.print(f"[red]✗ {message}[/red]")
            elif style == "warning":
                self.console.print(f"[yellow]⚠ {message}[/yellow]")
            else:
                self.console.print(f"[blue]ℹ {message}[/blue]")
        else:
            prefix = {"success": "✓", "error": "✗", "warning": "⚠"}.get(style, "ℹ")
            print(f"{prefix} {message}")

    def print_table(self, headers: List[str], rows: List[List[str]]):
        """打印表格"""
        if self.console:
            table = Table(show_header=True, header_style="bold magenta")
            for h in headers:
                table.add_column(h)
            for row in rows:
                table.add_row(*[str(c) for c in row])
            self.console.print(table)
        else:
            header_line = " | ".join(headers)
            print(header_line)
            print("-" * len(header_line))
            for row in rows:
                print(" | ".join(str(c) for c in row))

    def display_action_info(self, action_id: str, concept_dict: dict, stats: dict = None):
        """显示动作组信息"""
        if self.console:
            info = f"[bold]Action ID:[/bold] {action_id}\n"
            info += f"[bold]概念向量:[/bold]\n"
            for k, v in concept_dict.items():
                info += f"  - {k}: {v:.4f}\n"
            if stats:
                info += f"[bold]统计信息:[/bold]\n"
                info += f"  - 帧数: {stats.get('frame_count', 'N/A')}\n"
                info += f"  - 左髋均值: {stats.get('left_hip_mean', 'N/A'):.2f}\n"
                info += f"  - 右髋均值: {stats.get('right_hip_mean', 'N/A'):.2f}\n"
                info += f"  - 髋不对称度: {stats.get('hip_asymmetry', 'N/A'):.2f}\n"

            self.console.print(Panel(info, title="动作组信息", border_style="blue"))
        else:
            print(f"=== Action: {action_id} ===")
            print(f"概念向量: {concept_dict}")
            if stats:
                print(f"统计: 帧数={stats.get('frame_count')}")

    def display_comparison(self, action_a: dict, action_b: dict):
        """显示AB比较界面"""
        if self.console:
            table = Table(title="动作组比较", show_header=True)
            table.add_column("属性", style="cyan")
            table.add_column("A", style="green")
            table.add_column("B", style="yellow")

            for key in action_a.keys():
                table.add_row(key, str(action_a[key]), str(action_b[key]))

            self.console.print(table)
        else:
            print("=== A vs B ===")
            print(f"A: {action_a}")
            print(f"B: {action_b}")

    def get_rating(self, action_id: str) -> int:
        """获取绝对评分"""
        if self.console:
            choices = ["1", "2", "3", "4", "5"]
            choice = Prompt.ask(
                f"[bold cyan]请为动作组 [{action_id}] 评分 (1-5)[/bold cyan]",
                choices=choices,
                default="3"
            )
            return int(choice)
        else:
            while True:
                try:
                    rating = int(input(f"请为动作组 [{action_id}] 评分 (1-5): "))
                    if 1 <= rating <= 5:
                        return rating
                    print("请输入1-5之间的数字")
                except ValueError:
                    print("请输入有效的数字")

    def get_comparison(self, action_a_id: str, action_b_id: str) -> str:
        """获取比较结果 (支持 a/b/s 或自然语言描述, 语言描述走 laya/云端解析)"""
        pref, _, _ = self.get_comparison_raw(action_a_id, action_b_id)
        return pref

    def get_comparison_raw(self, action_a_id: str, action_b_id: str):
        """
        获取比较结果 + 原始语言输入
        返回: (preference 'A'|'B'|'same', raw_text|None, parse_result|None)
        """
        hint = "输入 A/B/S, 或用自然语言描述 (如: A更稳, B偏左打晃)"
        if self.console:
            raw = Prompt.ask(f"[bold cyan]{hint}[/bold cyan]", default="S")
        else:
            raw = input(f"{hint} [S]: ").strip() or "S"

        pref, raw_text, res, confident = self.resolve_preference(raw)

        # laya 给出非 same 结论但置信不高 -> 交互确认 (优化循环是交互场景)
        if (not confident) and res is not None and pref != "same":
            pick_conf = (res.answers.get("pick") or {}).get("answer_confidence", 0)
            try:
                if self.console:
                    confirm = Prompt.ask(
                        f"[yellow]laya 建议选 {pref} (p={pick_conf:.2f}), 确认?[/yellow] "
                        f"[A/B/S]",
                        choices=["A", "B", "S"], default=pref,
                    )
                    pref = {"S": "same"}.get(confirm, confirm)
                else:
                    confirm = input(f"laya 建议 {pref} (p={pick_conf:.2f}) [回车确认]: ").strip()
                    if confirm:
                        pref = {"a": "A", "b": "B", "s": "same"}.get(confirm.lower(), confirm)
            except Exception:
                pass  # stdin 关闭: 采纳 laya 建议

        return pref, raw_text, res

    @staticmethod
    def _rule_pick(text: str):
        """
        中文比较句规则提取 (laya 对中文比较句零样本不可靠, 规则先行)
        按分句归因: "A更稳"分句 -> A正向; "B偏左打晃"分句 -> B负向
        返回 'A'|'B'|'same'|None (None=规则不命中/矛盾)
        """
        import re
        t = text.strip()
        # 显式平局词 (先查: "A和B差不多" 也含"差不多")
        if re.search(r'(差不多|一样好|都可以|都行|分不出|没区别|半斤八两|平局)', t):
            return 'same'
        # 显式选择 ("选B吧A太慢了" -> B)
        chose_a = bool(re.search(r'(选|用|跟|投|留|定)A', t))
        chose_b = bool(re.search(r'(选|用|跟|投|留|定)B', t))
        if chose_a and not chose_b:
            return 'A'
        if chose_b and not chose_a:
            return 'B'

        pos_words = r'(更|挺|很|真|不错|可以|好|稳|直|强|优|棒|自然|行)'
        neg_words = r'(差|晃|偏|慢|摔|歪|拖|问题|不行|怪)'

        clauses = re.split(r'[,，。;；!?！？\n]+', t)
        a_pos = b_pos = a_crit = b_crit = False
        for cl in clauses:
            if not cl.strip():
                continue
            has_a = bool(re.search(r'(?<![A-Za-z])A(?![A-Za-z])', cl))
            has_b = bool(re.search(r'(?<![A-Za-z])B(?![A-Za-z])', cl))
            # 跨主语句 ("比B好"提到A则B在句中) —— 检查比较对象
            mentions_a = has_a or bool(re.search(r'比B', cl))
            mentions_b = has_b or bool(re.search(r'比A', cl))
            pos = bool(re.search(pos_words, cl))
            neg = bool(re.search(neg_words, cl))
            if mentions_a and not mentions_b:
                if pos:
                    a_pos = True
                if neg:
                    a_crit = True
            elif mentions_b and not mentions_a:
                if pos:
                    b_pos = True
                if neg:
                    b_crit = True
            elif mentions_a and mentions_b:
                # 同句同时提到两者 (如 "A和B都晃"): 分不清则标记双方负向
                if neg:
                    a_crit = True
                    b_crit = True

        a_signal = a_pos or b_crit   # A好 或 B差 -> A胜
        b_signal = b_pos or a_crit   # B好 或 A差 -> B胜
        if a_signal and not b_signal:
            return 'A'
        if b_signal and not a_signal:
            return 'B'
        return None

    @staticmethod
    def resolve_preference(raw: str):
        """
        把输入解析为 (preference, raw_text, parse_result, confident)
        优先级: 快捷键 -> 中文规则 -> laya 本地 -> 云端 -> 降级 same
        门控按 pick 单题置信度 (不被 stability 等拖累), >=0.55 视为 confident
        """
        import re
        low = (raw or "").strip()
        key = low.lower()
        quick = {'a': 'A', 'b': 'B', 's': 'same', 'same': 'same'}
        if key in quick:
            return quick[key], None, None, True

        # 0) 中文比较句规则 (对"A更稳,B偏左"类输入最可靠)
        rule = CLIUI._rule_pick(low)
        if rule is not None:
            # 规则命中也跑一次 laya 提取附带信号 (方向/稳定), 但 pick 以规则为准
            res = None
            try:
                from .laya_parser import LayaFeedbackParser
                res = LayaFeedbackParser().parse(low, mode="compare")
                if res.ok:
                    res.answers["pick"] = {"type": "choice", "choice": rule,
                                           "answer_confidence": 0.99}
            except Exception:
                pass
            return rule, low, res, True

        # 1) laya 本地解析 (compare 模式)
        try:
            from .laya_parser import LayaFeedbackParser
            parser = LayaFeedbackParser()
            res = parser.parse(low, mode="compare")
            if res.ok:
                pref = LayaFeedbackParser.to_comparison(res)
                pick_conf = float((res.answers.get("pick") or {}).get("answer_confidence", 0))
                if pref != "same" or pick_conf >= 0.55:
                    return pref, low, res, pick_conf >= 0.55
        except Exception:
            pass

        # 2) 云端 LLM 兜底
        try:
            from .cloud_llm import CloudLLM, wrap_as_laya_result
            cloud = CloudLLM()
            if cloud.available:
                ans = cloud.parse_feedback(low, mode="compare")
                if ans and ans.get("answers"):
                    res = wrap_as_laya_result(ans)
                    res.text = low
                    from .laya_parser import LayaFeedbackParser
                    return LayaFeedbackParser.to_comparison(res), low, res, True
        except Exception:
            pass

        # 3) 降级: 记录原文, 当作平局
        return "same", low, None, False

    def get_direction_feedback(self, action_id: str) -> int:
        """获取方向细粒度反馈"""
        if self.console:
            choice = Prompt.ask(
                f"[bold cyan]请选择 [{action_id}] 的偏移方向[/bold cyan]",
                choices=[str(i) for i in range(21)],
                default="10"
            )
            return int(choice) - 10
        else:
            print("方向选项: 偏左10(严重左偏) ... 直行 ... 偏右10(严重右偏)")
            print("请输入 0-20 (0=偏左10, 10=直行, 20=偏右10)")
            while True:
                try:
                    choice = int(input("请选择: "))
                    if 0 <= choice <= 20:
                        return choice - 10
                    print("请输入0-20之间的数字")
                except ValueError:
                    print("请输入有效的数字")

    def get_weight_adjustment(self, action_id: str) -> float:
        """获取权重调整"""
        if self.console:
            choice = Prompt.ask(
                f"[bold cyan]请调整 [{action_id}] 的权重[/bold cyan]",
                choices=["0.5", "1.0", "1.5", "2.0"],
                default="1.0"
            )
            return float(choice)
        else:
            print("权重选项: 0.5(降低), 1.0(不变), 1.5(提高), 2.0(显著提高)")
            while True:
                try:
                    weight = float(input("请选择权重: "))
                    if 0.1 <= weight <= 3.0:
                        return weight
                    print("请输入0.1-3.0之间的数字")
                except ValueError:
                    print("请输入有效的数字")

    def print_progress(self, iteration: int, best_reward: float, uncertainty: float):
        """打印进度"""
        if self.console:
            self.console.print(f"[bold]迭代 {iteration}[/bold] | "
                             f"最优奖励: [green]{best_reward:.3f}[/green] | "
                             f"不确定性: [yellow]{uncertainty:.3f}[/yellow]")
        else:
            print(f"Iter {iteration}: best={best_reward:.3f}, uncertainty={uncertainty:.3f}")

    def confirm(self, message: str) -> bool:
        """确认提示"""
        if self.console:
            return Confirm.ask(f"[bold]{message}[/bold]")
        else:
            while True:
                response = input(f"{message} (y/n): ").strip().lower()
                if response in ["y", "yes"]:
                    return True
                elif response in ["n", "no"]:
                    return False
                print("请输入 y 或 n")


class HumanFeedbackInterface:
    """
    人类反馈接口
    支持多种反馈模式
    """

    def __init__(self, ui: Optional[CLIUI] = None):
        self.ui = ui or CLIUI()

    def get_feedback(self, action_id: str, mode: FeedbackMode = FeedbackMode.RATING) -> HumanFeedback:
        """
        获取人类反馈
        """
        feedback = HumanFeedback(action_id=action_id)

        if mode == FeedbackMode.RATING:
            rating = self.ui.get_rating(action_id)
            feedback.rating = rating

        elif mode == FeedbackMode.DIRECTION:
            direction = self.ui.get_direction_feedback(action_id)
            feedback.direction_bias = direction

        elif mode == FeedbackMode.WEIGHT:
            weight = self.ui.get_weight_adjustment(action_id)
            feedback.weight_adjustment = weight

        return feedback

    def get_comparison_feedback(
        self,
        action_a_id: str,
        action_b_id: str,
        concept_a: dict = None,
        concept_b: dict = None
    ) -> Tuple[HumanFeedback, HumanFeedback]:
        """
        获取AB比较反馈 (支持自然语言: laya 本地解析, 低置信走云端, 再不行降级 same)
        """
        if concept_a and concept_b:
            self.ui.display_comparison(concept_a, concept_b)

        if hasattr(self.ui, "get_comparison_raw"):
            preference, raw_text, parse_res = self.ui.get_comparison_raw(action_a_id, action_b_id)
        else:
            preference, raw_text, parse_res = self.ui.get_comparison(action_a_id, action_b_id), None, None

        feedback_a = HumanFeedback(action_id=action_a_id)
        feedback_b = HumanFeedback(action_id=action_b_id)

        if preference == "A":
            feedback_a.rating = 4
            feedback_b.rating = 2
        elif preference == "B":
            feedback_a.rating = 2
            feedback_b.rating = 4
        else:
            feedback_a.rating = 3
            feedback_b.rating = 3

        feedback_a.preference = preference
        feedback_b.preference = "A" if preference == "B" else ("B" if preference == "A" else "same")

        # 语言描述中的额外信号 (方向/稳定) 归到胜者
        if raw_text:
            winner = feedback_a if preference == "A" else feedback_b
            winner.notes = f"[lang] {raw_text}"
            if parse_res is not None:
                try:
                    from .laya_parser import LayaFeedbackParser
                    extra = LayaFeedbackParser.to_feedback(action_a_id, parse_res)
                    winner.direction_bias = extra.direction_bias
                    winner.stability = extra.stability
                    winner.fell_down = extra.fell_down
                    winner.notes = extra.notes
                except Exception:
                    pass

        return feedback_a, feedback_b

    def get_combined_feedback(
        self,
        action_id: str,
        include_direction: bool = True
    ) -> HumanFeedback:
        """
        获取组合反馈 (评分 + 方向)
        """
        feedback = HumanFeedback(action_id=action_id)

        feedback.rating = self.ui.get_rating(action_id)

        if include_direction:
            self.ui.print_status("接下来请提供方向反馈...", "info")
            direction = self.ui.get_direction_feedback(action_id)
            feedback.direction_bias = direction

        return feedback
