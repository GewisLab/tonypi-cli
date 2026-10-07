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
        """获取比较结果"""
        if self.console:
            choice = Prompt.ask(
                f"[bold cyan]哪个更好?[/bold cyan]",
                choices=["A", "B", "same"],
                default="same"
            )
            return choice
        else:
            while True:
                choice = input("哪个更好? (A/B/same): ").strip().upper()
                if choice in ["A", "B", "SAME"]:
                    return choice
                print("请输入 A, B, 或 same")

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
        获取AB比较反馈
        """
        if concept_a and concept_b:
            self.ui.display_comparison(concept_a, concept_b)

        preference = self.ui.get_comparison(action_a_id, action_b_id)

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
