import typer
from typing import Optional
from pathlib import Path
import sys

try:
    from rich.console import Console
    from rich.table import Table
    from rich.prompt import Prompt
    from rich import print as rprint
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


from ..core.d6a_io import D6aReader, D6aWriter
from ..core.encoder import ActionSpace, ActionEncoder, ActionDecoder
from ..feedback.interface import HumanFeedbackInterface, FeedbackMode
from ..feedback.types import HumanFeedback, DIRECTION_BIAS_LEVELS, OptimizationWeights
from ..models.surrogate import RewardComputer
from ..optimizer.prior import PriorBuilder
from ..optimizer.optimizer import BayesianOptimizer
from ..storage.database import ExperimentDatabase
from ..storage.config import Config

app = typer.Typer(add_completion=False, help="Gewis Lab - Interactive Learning CLI for TonyPi")

FEEDBACK_CHOICES = [str(i) for i in range(21)]


def print_banner():
    """打印品牌Banner"""
    if HAS_RICH:
        console.print("""[bold cyan]
    ██████╗ ███████╗██╗    ██╗██╗███████╗    ██╗      █████╗ ██████╗
   ██╔════╝ ██╔════╝██║    ██║██║██╔════╝    ██║     ██╔══██╗██╔══██╗
   ██║  ███╗█████╗  ██║ █╗ ██║██║███████╗    ██║     ███████║██████╔╝
   ██║   ██║██╔══╝  ██║███╗██║██║╚════██║    ██║     ██╔══██║██╔══██╗
   ╚██████╔╝███████╗╚███╔███╔╝██║███████║    ███████╗██║  ██║██████╔╝
    ╚═════╝ ╚══════╝ ╚══╝╚══╝ ╚═╝╚══════╝    ╚══════╝╚═╝  ╚═╝╚═════╝
[/bold cyan]""")

        console.print("""[dim]   Gewis Lab Interactive Learning CLI[/dim]""")
    else:
        print("Gewis Lab")
        print("Interactive Learning CLI")


@app.command()
def init(
    base_action: Optional[str] = typer.Option(None, help="基准动作d6a文件"),
    force: bool = typer.Option(False, help="强制重新初始化")
):
    """
    初始化TonyPi优化项目
    """
    print_banner()

    project_dir = Path(".tonypi")
    if project_dir.exists() and not force:
        if HAS_RICH:
            console.print("[yellow]项目已存在，使用 --force 重新初始化[/yellow]")
        else:
            print("项目已存在，使用 --force 重新初始化")
        return

    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "outputs").mkdir(exist_ok=True)
    (project_dir / "outputs/candidates").mkdir(exist_ok=True)
    (project_dir / "priors").mkdir(exist_ok=True)

    config = Config()
    if base_action:
        config.base_action = base_action
    config.save()

    db = ExperimentDatabase()
    db.save()

    if HAS_RICH:
        console.print(f"[green]✓ 项目初始化完成[/green]")
        console.print(f"  目录: {project_dir}")
        console.print(f"  配置: {project_dir / 'config.yaml'}")
        console.print(f"  数据库: {project_dir / 'database.json'}")
    else:
        print(f"项目初始化完成: {project_dir}")


@app.command()
def scan(
    directory: str = typer.Argument(..., help="d6a文件目录"),
    output: Optional[str] = typer.Option(None, help="先验输出文件")
):
    """
    扫描d6a目录，构建先验知识库
    """
    print_banner()

    builder = PriorBuilder()

    if HAS_RICH:
        console.print(f"[cyan]扫描目录: {directory}[/cyan]")
    else:
        print(f"扫描目录: {directory}")

    try:
        priors = builder.scan_directory(directory)
    except FileNotFoundError as e:
        if HAS_RICH:
            console.print(f"[red]✗ 错误: {e}[/red]")
        else:
            print(f"错误: {e}")
        raise typer.Exit(1)

    stats = builder.get_prior_statistics()

    if HAS_RICH:
        console.print(f"[green]✓ 扫描完成: {len(priors)} 个d6a文件[/green]")

        table = Table(title="先验统计")
        table.add_column("指标", style="cyan")
        table.add_column("值", style="yellow")

        table.add_row("样本数量", str(stats['count']))
        table.add_row("平均偏移", f"{stats['bias_mean']:.4f}")
        table.add_row("偏移标准差", f"{stats['bias_std']:.4f}")
        table.add_row("最小偏移", f"{stats['min_bias']:.4f}")
        table.add_row("最大偏移", f"{stats['max_bias']:.4f}")

        console.print(table)

        console.print("\n[bold]前5个样本:[/bold]")
        for i, prior in enumerate(priors[:5]):
            console.print(f"  {i+1}. {prior['file_name']}: bias={prior['bias_estimate']:.4f}, weight={prior['weight']:.2f}")
    else:
        print(f"扫描完成: {len(priors)} 个d6a文件")
        print(f"统计: {stats}")

    if output:
        builder.save(output)
        if HAS_RICH:
            console.print(f"[green]✓ 先验已保存: {output}[/green]")
        else:
            print(f"先验已保存: {output}")


@app.command()
def info(
    d6a_file: str = typer.Argument(..., help="d6a文件路径"),
    verbose: bool = typer.Option(False, help="显示详细信息")
):
    """
    显示d6a文件信息
    """
    try:
        reader = D6aReader(d6a_file)
        data = reader.read()
        stats = reader.get_statistics()
    except FileNotFoundError:
        if HAS_RICH:
            console.print(f"[red]✗ 文件不存在: {d6a_file}[/red]")
        else:
            print(f"文件不存在: {d6a_file}")
        raise typer.Exit(1)

    if HAS_RICH:
        console.print(f"\n[bold]文件:[/bold] {stats['file']}")
        console.print(f"[bold]帧数:[/bold] {stats['frame_count']}")
        console.print(f"[bold]舵机数:[/bold] {stats['servo_count']}")

        table = Table(title="关键统计", show_header=True)
        table.add_column("指标", style="cyan")
        table.add_column("值", style="yellow")

        table.add_row("左髋均值", f"{stats.get('left_hip_mean', 0):.2f}")
        table.add_row("右髋均值", f"{stats.get('right_hip_mean', 0):.2f}")
        table.add_row("髋不对称度", f"{stats.get('hip_asymmetry', 0):.2f}")
        table.add_row("左髋标准差", f"{stats.get('left_hip_std', 0):.2f}")
        table.add_row("右髋标准差", f"{stats.get('right_hip_std', 0):.2f}")

        console.print(table)

        if verbose:
            console.print("\n[bold]所有舵机统计:[/bold]")
            for i, name in enumerate(data.get('servo_names', [])):
                mean_key = f'{name}_mean'
                std_key = f'{name}_std'
                if mean_key in stats:
                    console.print(f"  {name}: mean={stats[mean_key]:.2f}, std={stats.get(std_key, 0):.2f}")
    else:
        print(f"\n=== {d6a_file} ===")
        print(f"帧数: {stats['frame_count']}")
        print(f"舵机数: {stats['servo_count']}")
        print(f"左髋均值: {stats.get('left_hip_mean', 0):.2f}")
        print(f"右髋均值: {stats.get('right_hip_mean', 0):.2f}")
        print(f"髋不对称度: {stats.get('hip_asymmetry', 0):.2f}")


@app.command()
def eval(
    d6a_file: str = typer.Argument(None, help="d6a文件路径 (不提供则进入循环模式)"),
    rating: Optional[int] = typer.Option(None, help="1-5评分"),
    loop: bool = typer.Option(False, "--loop", help="循环交互模式")
):
    """
    评估动作组 (不带参数时进入循环交互模式)
    """
    print_banner()

    ui = HumanFeedbackInterface()
    db = ExperimentDatabase()

    def do_eval(d6a_path):
        if not Path(d6a_path).exists():
            if HAS_RICH:
                console.print(f"[red]✗ 文件不存在: {d6a_path}[/red]")
            else:
                print(f"文件不存在: {d6a_path}")
            return None

        try:
            reader = D6aReader(d6a_path)
            stats = reader.get_statistics()
        except Exception as e:
            if HAS_RICH:
                console.print(f"[red]✗ 解析错误: {e}[/red]")
            else:
                print(f"解析错误: {e}")
            return None

        feedback = HumanFeedback(action_id=d6a_path)

        if rating is not None:
            feedback.rating = rating
        else:
            feedback.rating = ui.ui.get_rating(Path(d6a_path).name)
            direction_idx = ui.ui.get_direction_feedback(Path(d6a_path).name)
            feedback.direction_bias = direction_idx

        reward = RewardComputer.compute_multi_objective_reward(
            rating=feedback.rating,
            direction_bias=feedback.direction_bias
        )

        db.add_feedback(feedback.to_dict())

        if HAS_RICH:
            console.print(f"[green]✓ 评估完成[/green]")
            console.print(f"  评分: {feedback.rating}/5")
            if feedback.direction_bias is not None:
                console.print(f"  方向: {DIRECTION_BIAS_LEVELS[feedback.direction_bias + 10]}")
            console.print(f"  综合奖励: {reward:.4f}")
        else:
            print(f"评估完成: rating={feedback.rating}, direction={feedback.direction_bias}, reward={reward:.4f}")

        return True

    if loop or d6a_file is None:
        if HAS_RICH:
            console.print("[yellow]进入循环评估模式，输入 'q' 退出[/yellow]")
        else:
            print("进入循环评估模式，输入 'q' 退出")

        while True:
            if HAS_RICH:
                console.print("")
                d6a_path = Prompt.ask("[bold cyan]请输入d6a文件路径 (或 'q' 退出)[/bold cyan]")
            else:
                d6a_path = input("请输入d6a文件路径 (或 'q' 退出): ")

            if d6a_path.lower() in ['q', 'quit', 'exit']:
                if HAS_RICH:
                    console.print("[green]再见![/green]")
                else:
                    print("再见!")
                break

            if not d6a_path.strip():
                continue

            do_eval(d6a_path)
    else:
        do_eval(d6a_file)


@app.command()
def compare(
    file_a: str = typer.Argument(..., help="动作组A文件"),
    file_b: str = typer.Argument(..., help="动作组B文件")
):
    """
    对比两个动作组
    """
    print_banner()

    if not Path(file_a).exists():
        if HAS_RICH:
            console.print(f"[red]✗ 文件不存在: {file_a}[/red]")
        else:
            print(f"文件不存在: {file_a}")
        raise typer.Exit(1)

    if not Path(file_b).exists():
        if HAS_RICH:
            console.print(f"[red]✗ 文件不存在: {file_b}[/red]")
        else:
            print(f"文件不存在: {file_b}")
        raise typer.Exit(1)

    try:
        stats_a = D6aReader(file_a).get_statistics()
        stats_b = D6aReader(file_b).get_statistics()
    except Exception as e:
        if HAS_RICH:
            console.print(f"[red]✗ 解析错误: {e}[/red]")
        else:
            print(f"解析错误: {e}")
        raise typer.Exit(1)

    ui = HumanFeedbackInterface()

    concept_a = {
        '文件': Path(file_a).name,
        '帧数': stats_a.get('frame_count', 0),
        '左髋均值': f"{stats_a.get('left_hip_mean', 0):.2f}",
        '右髋均值': f"{stats_b.get('right_hip_mean', 0):.2f}",
        '髋不对称度': f"{stats_a.get('hip_asymmetry', 0):.2f}"
    }

    concept_b = {
        '文件': Path(file_b).name,
        '帧数': stats_b.get('frame_count', 0),
        '左髋均值': f"{stats_a.get('left_hip_mean', 0):.2f}",
        '右髋均值': f"{stats_b.get('right_hip_mean', 0):.2f}",
        '髋不对称度': f"{stats_b.get('hip_asymmetry', 0):.2f}"
    }

    feedback_a, feedback_b = ui.get_comparison_feedback(
        Path(file_a).name,
        Path(file_b).name,
        concept_a,
        concept_b
    )

    db = ExperimentDatabase()
    db.add_feedback(feedback_a.to_dict())
    db.add_feedback(feedback_b.to_dict())

    if HAS_RICH:
        console.print(f"[green]✓ 对比完成[/green]")
        console.print(f"  选择: {feedback_a.preference}")
    else:
        print(f"对比完成: preference={feedback_a.preference}")


@app.command()
def feedback(
    d6a_file: str = typer.Argument(..., help="d6a文件路径"),
    direction: int = typer.Option(10, help="方向 0-20 (0=偏左10, 10=直行, 20=偏右10)"),
    stability: Optional[float] = typer.Option(None, help="稳定性 0.0-1.0"),
    notes: Optional[str] = typer.Option(None, help="备注")
):
    """
    提供方向细粒度反馈
    """
    print_banner()

    if not Path(d6a_file).exists():
        if HAS_RICH:
            console.print(f"[red]✗ 文件不存在: {d6a_file}[/red]")
        else:
            print(f"文件不存在: {d6a_file}")
        raise typer.Exit(1)

    feedback = HumanFeedback(action_id=d6a_file)
    feedback.direction_bias = direction - 10
    feedback.stability = stability
    feedback.notes = notes

    reward = RewardComputer.compute_multi_objective_reward(
        direction_bias=feedback.direction_bias,
        stability=feedback.stability
    )

    db = ExperimentDatabase()
    db.add_feedback(feedback.to_dict())

    if HAS_RICH:
        console.print(f"[green]✓ 反馈已记录[/green]")
        console.print(f"  方向: {DIRECTION_BIAS_LEVELS[direction]}")
        if stability:
            console.print(f"  稳定性: {stability:.2f}")
        console.print(f"  奖励: {reward:.4f}")
    else:
        print(f"反馈已记录: direction={direction}, stability={stability}, reward={reward:.4f}")


@app.command()
def weight(
    d6a_file: str = typer.Argument(..., help="d6a文件路径"),
    adjustment: float = typer.Option(1.0, help="权重调整 0.5-2.0")
):
    """
    标记d6a权重 (影响先验)
    """
    print_banner()

    feedback = HumanFeedback(action_id=d6a_file)
    feedback.weight_adjustment = adjustment

    db = ExperimentDatabase()
    db.add_feedback(feedback.to_dict())

    if HAS_RICH:
        console.print(f"[green]✓ 权重已标记[/green]")
        console.print(f"  文件: {d6a_file}")
        console.print(f"  权重: {adjustment}")
    else:
        print(f"权重已标记: {d6a_file}, adjustment={adjustment}")


@app.command()
def optimize(
    base_action: str = typer.Option(..., "--base", help="基准动作d6a文件"),
    max_iter: int = typer.Option(20, help="最大迭代次数"),
    strategy: str = typer.Option("ei", help="优化策略: ei/ucb/thompson"),
    weights: Optional[str] = typer.Option(None, help="权重, e.g., stability=0.5,straightness=0.3,speed=0.2"),
    priors: Optional[str] = typer.Option(None, help="先验文件路径")
):
    """
    启动优化循环
    """
    print_banner()

    if not Path(base_action).exists():
        if HAS_RICH:
            console.print(f"[red]✗ 基准动作文件不存在: {base_action}[/red]")
        else:
            print(f"基准动作文件不存在: {base_action}")
        raise typer.Exit(1)

    opt_weights = OptimizationWeights()
    if weights:
        try:
            parts = weights.split(',')
            for part in parts:
                key, value = part.split('=')
                if hasattr(opt_weights, key):
                    setattr(opt_weights, key, float(value))
        except Exception as e:
            if HAS_RICH:
                console.print(f"[red]✗ 权重解析错误: {e}[/red]")
            else:
                print(f"权重解析错误: {e}")
            raise typer.Exit(1)

    prior_builder = None
    if priors and Path(priors).exists():
        prior_builder = PriorBuilder()
        prior_builder.load(priors)

    action_space = ActionSpace(base_action)
    optimizer = BayesianOptimizer(
        action_space=action_space,
        weights=opt_weights,
        prior_builder=prior_builder
    )

    if HAS_RICH:
        console.print(f"[cyan]开始优化...[/cyan]")
        console.print(f"  基准: {base_action}")
        console.print(f"  策略: {strategy}")
        console.print(f"  权重: stability={opt_weights.stability}, straightness={opt_weights.straightness}, speed={opt_weights.speed}")
        console.print(f"  最大迭代: {max_iter}")
    else:
        print(f"开始优化: base={base_action}, strategy={strategy}, max_iter={max_iter}")

    best_concept, best_reward = optimizer.run(
        max_iter=max_iter,
        strategy=strategy,
        show_progress=True
    )

    if best_concept is not None:
        best_path = ".tonypi/outputs/best_action.d6a"
        action_space.concept_to_d6a(best_concept, best_path)

        if HAS_RICH:
            console.print(f"\n[bold green]✓ 优化完成![/bold green]")
            console.print(f"  最优奖励: {best_reward:.4f}")
            console.print(f"  最优概念: {optimizer.action_space.concept_to_dict(best_concept)}")
            console.print(f"  输出文件: {best_path}")
        else:
            print(f"\n优化完成: best_reward={best_reward:.4f}, output={best_path}")
    else:
        if HAS_RICH:
            console.print("[yellow]未能找到有效解[/yellow]")
        else:
            print("未能找到有效解")


@app.command()
def analyze(
    show_history: bool = typer.Option(False, help="显示历史记录"),
    predict: bool = typer.Option(True, help="显示预测")
):
    """
    分析当前优化状态
    """
    print_banner()

    db = ExperimentDatabase()
    stats = db.get_statistics()

    if HAS_RICH:
        console.print("[bold]数据库统计:[/bold]")
        console.print(f"  实验总数: {stats['total_experiments']}")
        console.print(f"  反馈总数: {stats['total_feedback']}")
        console.print(f"  有最优解: {'是' if stats['has_best'] else '否'}")

        if show_history:
            feedback_history = db.get_feedback_history()
            if feedback_history:
                console.print(f"\n[bold]最近反馈:[/bold]")
                for fb in feedback_history[-5:]:
                    console.print(f"  {fb['action_id']}: rating={fb.get('rating')}, direction={fb.get('direction_bias')}")
    else:
        print(f"数据库统计: {stats}")

        if show_history:
            feedback_history = db.get_feedback_history()
            if feedback_history:
                print("\n最近反馈:")
                for fb in feedback_history[-5:]:
                    print(f"  {fb['action_id']}: rating={fb.get('rating')}, direction={fb.get('direction_bias')}")


@app.command()
def export(
    concept_vector: str = typer.Argument(..., help="概念向量 JSON, e.g., '[0.0, 1.0, 1.0, 1.0]'"),
    base_action: str = typer.Option(..., "--base", help="基准动作d6a文件"),
    output: str = typer.Option("output.d6a", help="输出文件")
):
    """
    导出动作组
    """
    import json

    try:
        concept = json.loads(concept_vector)
        concept = __import__('numpy').array(concept)
    except Exception as e:
        if HAS_RICH:
            console.print(f"[red]✗ 概念向量解析错误: {e}[/red]")
        else:
            print(f"概念向量解析错误: {e}")
        raise typer.Exit(1)

    if not Path(base_action).exists():
        if HAS_RICH:
            console.print(f"[red]✗ 基准动作文件不存在: {base_action}[/red]")
        else:
            print(f"基准动作文件不存在: {base_action}")
        raise typer.Exit(1)

    action_space = ActionSpace(base_action)
    action_space.concept_to_d6a(concept, output)

    if HAS_RICH:
        console.print(f"[green]✓ 动作组已导出: {output}[/green]")
    else:
        print(f"动作组已导出: {output}")


@app.command()
def shell():
    """
    启动统一交互式Shell (所有功能集成在一个会话中)
    """
    print_banner()

    if HAS_RICH:
        console.print("[bold yellow]欢迎使用 TonyPi 交互式学习系统[/bold yellow]")
        console.print("[dim]输入数字选择功能，输入 'q' 退出[/dim]\n")
    else:
        print("欢迎使用 TonyPi 交互式学习系统")
        print("输入数字选择功能，输入 'q' 退出\n")

    ui = HumanFeedbackInterface()
    db = ExperimentDatabase()
    optimizer = None

    def show_menu():
        if HAS_RICH:
            console.print("")
            console.print("[bold cyan]╭─────────────────────────────────────╮[/bold cyan]")
            console.print("[bold cyan]│[/bold cyan]         TonyPi 交互式菜单          [bold cyan]│[/bold cyan]")
            console.print("[bold cyan]╰─────────────────────────────────────╯[/bold cyan]")
            console.print("[1] 评估动作组")
            console.print("[2] 对比动作组")
            console.print("[3] 提供方向反馈")
            console.print("[4] 标记权重")
            console.print("[5] 启动优化循环")
            console.print("[6] 查看当前状态")
            console.print("[7] 扫描d6a目录构建先验")
            console.print("[8] 导出最佳动作组")
            console.print("[q] 退出")
            console.print("")
        else:
            print("")
            print("=== TonyPi 交互式菜单 ===")
            print("[1] 评估动作组")
            print("[2] 对比动作组")
            print("[3] 提供方向反馈")
            print("[4] 标记权重")
            print("[5] 启动优化循环")
            print("[6] 查看当前状态")
            print("[7] 扫描d6a目录构建先验")
            print("[8] 导出最佳动作组")
            print("[q] 退出")
            print("")

    while True:
        show_menu()

        if HAS_RICH:
            choice = Prompt.ask("[bold green]请选择[/bold green]")
        else:
            choice = input("请选择: ").strip()

        if choice.lower() in ['q', 'quit', 'exit']:
            if HAS_RICH:
                console.print("[green]再见![/green]")
            else:
                print("再见!")
            break

        if choice == '1':
            if HAS_RICH:
                d6a_path = Prompt.ask("[bold cyan]请输入d6a文件路径[/bold cyan]")
            else:
                d6a_path = input("请输入d6a文件路径: ").strip()

            if not Path(d6a_path).exists():
                if HAS_RICH:
                    console.print(f"[red]✗ 文件不存在: {d6a_path}[/red]")
                else:
                    print(f"文件不存在: {d6a_path}")
                continue

            try:
                reader = D6aReader(d6a_path)
                stats = reader.get_statistics()
            except Exception as e:
                if HAS_RICH:
                    console.print(f"[red]✗ 解析错误: {e}[/red]")
                else:
                    print(f"解析错误: {e}")
                continue

            if HAS_RICH:
                console.print(f"[yellow]文件: {stats['file']}[/yellow]")
                console.print(f"帧数: {stats['frame_count']}, 舵机数: {stats['servo_count']}")
            else:
                print(f"文件: {stats['file']}")
                print(f"帧数: {stats['frame_count']}, 舵机数: {stats['servo_count']}")

            feedback = HumanFeedback(action_id=d6a_path)

            if HAS_RICH:
                rating_str = Prompt.ask("[bold cyan]请评分 (1-5)[/bold cyan]", default="3")
                direction_str = Prompt.ask("[bold cyan]请选择方向 (0-20, 0=偏左10, 10=直行, 20=偏右10)[/bold cyan]", default="10")
            else:
                rating_str = input("请评分 (1-5) [默认3]: ").strip() or "3"
                direction_str = input("请选择方向 (0-20) [默认10]: ").strip() or "10"

            feedback.rating = int(rating_str)
            feedback.direction_bias = int(direction_str) - 10

            reward = RewardComputer.compute_multi_objective_reward(
                rating=feedback.rating,
                direction_bias=feedback.direction_bias
            )

            db.add_feedback(feedback.to_dict())

            if HAS_RICH:
                console.print(f"[green]✓ 评估完成[/green]")
                console.print(f"  评分: {feedback.rating}/5")
                console.print(f"  方向: {DIRECTION_BIAS_LEVELS[feedback.direction_bias + 10]}")
                console.print(f"  综合奖励: {reward:.4f}")
            else:
                print(f"评估完成: rating={feedback.rating}, direction={feedback.direction_bias}, reward={reward:.4f}")

        elif choice == '2':
            if HAS_RICH:
                file_a = Prompt.ask("[bold cyan]请输入动作组A路径[/bold cyan]")
                file_b = Prompt.ask("[bold cyan]请输入动作组B路径[/bold cyan]")
            else:
                file_a = input("请输入动作组A路径: ").strip()
                file_b = input("请输入动作组B路径: ").strip()

            if not Path(file_a).exists() or not Path(file_b).exists():
                if HAS_RICH:
                    console.print("[red]✗ 文件不存在[/red]")
                else:
                    print("文件不存在")
                continue

            try:
                stats_a = D6aReader(file_a).get_statistics()
                stats_b = D6aReader(file_b).get_statistics()
            except Exception as e:
                if HAS_RICH:
                    console.print(f"[red]✗ 解析错误: {e}[/red]")
                else:
                    print(f"解析错误: {e}")
                continue

            if HAS_RICH:
                console.print(f"[yellow]A: {Path(file_a).name} (bias={stats_a.get('hip_asymmetry', 0):.2f})[/yellow]")
                console.print(f"[yellow]B: {Path(file_b).name} (bias={stats_b.get('hip_asymmetry', 0):.2f})[/yellow]")
                pref = Prompt.ask("[bold cyan]哪个更好? (a/b/s)[/bold cyan]", choices=['a', 'b', 's'], default='s')
            else:
                print(f"A: {Path(file_a).name}")
                print(f"B: {Path(file_b).name}")
                pref = input("哪个更好? (a/b/s) [默认s]: ").strip() or 's'

            preference_map = {'a': 'A_preferred', 'b': 'B_preferred', 's': 'same'}
            fb_a = HumanFeedback(action_id=file_a, preference=preference_map[pref])
            fb_b = HumanFeedback(action_id=file_b, preference=preference_map[pref])

            db.add_feedback(fb_a.to_dict())
            db.add_feedback(fb_b.to_dict())

            if HAS_RICH:
                console.print(f"[green]✓ 对比完成: {preference_map[pref]}[/green]")
            else:
                print(f"对比完成: {preference_map[pref]}")

        elif choice == '3':
            if HAS_RICH:
                d6a_path = Prompt.ask("[bold cyan]请输入d6a文件路径[/bold cyan]")
                direction_str = Prompt.ask("[bold cyan]方向 (0-20, 0=偏左10, 10=直行, 20=偏右10)[/bold cyan]", default="10")
                stability_str = Prompt.ask("[bold cyan]稳定性 (0.0-1.0, 可跳过)[/bold cyan]", default="")
            else:
                d6a_path = input("请输入d6a文件路径: ").strip()
                direction_str = input("方向 (0-20) [默认10]: ").strip() or "10"
                stability_str = input("稳定性 (0.0-1.0, 可跳过): ").strip()

            if not Path(d6a_path).exists():
                if HAS_RICH:
                    console.print(f"[red]✗ 文件不存在[/red]")
                else:
                    print("文件不存在")
                continue

            feedback = HumanFeedback(action_id=d6a_path)
            feedback.direction_bias = int(direction_str) - 10
            if stability_str:
                feedback.stability = float(stability_str)

            reward = RewardComputer.compute_multi_objective_reward(
                direction_bias=feedback.direction_bias,
                stability=feedback.stability
            )

            db.add_feedback(feedback.to_dict())

            if HAS_RICH:
                console.print(f"[green]✓ 反馈已记录: {DIRECTION_BIAS_LEVELS[feedback.direction_bias + 10]}[/green]")
                console.print(f"  奖励: {reward:.4f}")
            else:
                print(f"反馈已记录: direction={feedback.direction_bias}, reward={reward:.4f}")

        elif choice == '4':
            if HAS_RICH:
                d6a_path = Prompt.ask("[bold cyan]请输入d6a文件路径[/bold cyan]")
                adj_str = Prompt.ask("[bold cyan]权重调整 (0.5-2.0, 1.0=不变)[/bold cyan]", default="1.0")
            else:
                d6a_path = input("请输入d6a文件路径: ").strip()
                adj_str = input("权重调整 (0.5-2.0) [默认1.0]: ").strip() or "1.0"

            feedback = HumanFeedback(action_id=d6a_path)
            feedback.weight_adjustment = float(adj_str)
            db.add_feedback(feedback.to_dict())

            if HAS_RICH:
                console.print(f"[green]✓ 权重已标记: {adj_str}[/green]")
            else:
                print(f"权重已标记: {adj_str}")

        elif choice == '5':
            if HAS_RICH:
                base_action = Prompt.ask("[bold cyan]请输入基准d6a文件路径[/bold cyan]")
                max_iter_str = Prompt.ask("[bold cyan]最大迭代次数[/bold cyan]", default="10")
                strategy = Prompt.ask("[bold cyan]优化策略 (ei/ucb/thompson)[/bold cyan]", default="ei")
            else:
                base_action = input("请输入基准d6a文件路径: ").strip()
                max_iter_str = input("最大迭代次数 [默认10]: ").strip() or "10"
                strategy = input("优化策略 (ei/ucb/thompson) [默认ei]: ").strip() or "ei"

            if not Path(base_action).exists():
                if HAS_RICH:
                    console.print(f"[red]✗ 文件不存在[/red]")
                else:
                    print("文件不存在")
                continue

            opt_weights = OptimizationWeights()

            if HAS_RICH:
                weights_str = Prompt.ask("[bold cyan]目标权重 (格式: stability=0.5,straightness=0.3,speed=0.2, 可跳过)[/bold cyan]", default="")
            else:
                weights_str = input("目标权重 (可跳过): ").strip()

            if weights_str:
                try:
                    for part in weights_str.split(','):
                        key, value = part.split('=')
                        if hasattr(opt_weights, key):
                            setattr(opt_weights, key, float(value))
                except Exception as e:
                    if HAS_RICH:
                        console.print(f"[red]✗ 权重解析错误[/red]")
                    else:
                        print(f"权重解析错误")
                    continue

            action_space = ActionSpace(base_action)
            optimizer = BayesianOptimizer(
                action_space=action_space,
                weights=opt_weights
            )

            if HAS_RICH:
                console.print(f"[cyan]开始优化...[/cyan]")
            else:
                print("开始优化...")

            best_concept, best_reward = optimizer.run(
                max_iter=int(max_iter_str),
                strategy=strategy,
                show_progress=True
            )

            if best_concept is not None:
                best_path = ".tonypi/outputs/best_action.d6a"
                action_space.concept_to_d6a(best_concept, best_path)

                if HAS_RICH:
                    console.print(f"\n[bold green]✓ 优化完成![/bold green]")
                    console.print(f"  最优奖励: {best_reward:.4f}")
                    console.print(f"  输出文件: {best_path}")
                else:
                    print(f"优化完成: best_reward={best_reward:.4f}")
            else:
                if HAS_RICH:
                    console.print("[yellow]未能找到有效解[/yellow]")
                else:
                    print("未能找到有效解")

        elif choice == '6':
            stats = db.get_statistics()
            feedback_history = db.get_feedback_history()

            if HAS_RICH:
                console.print("[bold]=== 当前状态 ===[/bold]")
                console.print(f"  实验总数: {stats['total_experiments']}")
                console.print(f"  反馈总数: {stats['total_feedback']}")
                console.print(f"  有最优解: {'是' if stats['has_best'] else '否'}")
                if feedback_history:
                    console.print(f"\n[bold]最近反馈:[/bold]")
                    for fb in feedback_history[-5:]:
                        r = fb.get('rating', 'N/A')
                        d = fb.get('direction_bias', 'N/A')
                        console.print(f"  {Path(fb['action_id']).name}: rating={r}, direction={d}")
            else:
                print("=== 当前状态 ===")
                print(f"实验总数: {stats['total_experiments']}")
                print(f"反馈总数: {stats['total_feedback']}")
                print(f"有最优解: {'是' if stats['has_best'] else '否'}")

        elif choice == '7':
            if HAS_RICH:
                directory = Prompt.ask("[bold cyan]请输入d6a目录路径[/bold cyan]")
            else:
                directory = input("请输入d6a目录路径: ").strip()

            builder = PriorBuilder()

            try:
                all_priors = builder.scan_directory(directory)
            except FileNotFoundError as e:
                if HAS_RICH:
                    console.print(f"[red]✗ 错误: {e}[/red]")
                else:
                    print(f"错误: {e}")
                continue

            if HAS_RICH:
                console.print(f"\n[bold]扫描到 {len(all_priors)} 个d6a文件:[/bold]")
                console.print("[dim]输入要排除的文件编号 (逗号分隔，如 1,3,5)，或直接回车保留全部[/dim]\n")
                for i, p in enumerate(all_priors):
                    bias_sign = "+" if p['bias_estimate'] >= 0 else ""
                    console.print(f"  [{i+1}] {p['file_name']}: bias={bias_sign}{p['bias_estimate']:.4f}")
            else:
                print(f"\n扫描到 {len(all_priors)} 个d6a文件:")
                for i, p in enumerate(all_priors):
                    print(f"  [{i+1}] {p['file_name']}: bias={p['bias_estimate']:.4f}")

            if HAS_RICH:
                exclude_input = Prompt.ask("\n[bold cyan]排除编号 (直接回车保留全部)[/bold cyan]", default="")
            else:
                exclude_input = input("\n排除编号 (逗号分隔，直接回车保留全部): ").strip()

            priors = all_priors
            if exclude_input:
                try:
                    exclude_indices = [int(x.strip()) - 1 for x in exclude_input.split(',')]
                    priors = [p for i, p in enumerate(all_priors) if i not in exclude_indices]
                    excluded_names = [all_priors[i]['file_name'] for i in exclude_indices]
                    if HAS_RICH:
                        console.print(f"[yellow]已排除 {len(excluded_names)} 个文件:[/yellow]")
                        for name in excluded_names[:5]:
                            console.print(f"  - {name}")
                        if len(excluded_names) > 5:
                            console.print(f"  ... 还有 {len(excluded_names) - 5} 个")
                except ValueError:
                    if HAS_RICH:
                        console.print("[yellow]输入格式错误，保留全部文件[/yellow]")
                    else:
                        print("输入格式错误，保留全部文件")
                    priors = all_priors

            builder.priors = priors

            if HAS_RICH:
                console.print(f"\n[bold]最终保留 {len(priors)} 个文件构建先验[/bold]")
            else:
                print(f"\n最终保留 {len(priors)} 个文件构建先验")

            stats = builder.get_prior_statistics()

            if HAS_RICH:
                console.print(f"\n[green]✓ 先验统计[/green]")
                console.print(f"  样本数量: {stats['count']}")
                console.print(f"  平均偏移: {stats['bias_mean']:.4f}")
                console.print(f"  偏移标准差: {stats['bias_std']:.4f}")
            else:
                print(f"先验统计: count={stats['count']}, bias_mean={stats['bias_mean']:.4f}, bias_std={stats['bias_std']:.4f}")

        elif choice == '8':
            if optimizer is None:
                if HAS_RICH:
                    console.print("[yellow]请先运行优化 (选项5)[/yellow]")
                else:
                    print("请先运行优化")
                continue

            if HAS_RICH:
                output = Prompt.ask("[bold cyan]输出文件路径[/bold cyan]", default=".tonypi/outputs/best_action.d6a")
            else:
                output = input("输出文件路径 [默认.tonypi/outputs/best_action.d6a]: ").strip() or ".tonypi/outputs/best_action.d6a"

            if HAS_RICH:
                console.print(f"[green]✓ 动作组已导出: {output}[/green]")
            else:
                print(f"动作组已导出: {output}")

        else:
            if HAS_RICH:
                console.print("[yellow]无效选择，请重试[/yellow]")
            else:
                print("无效选择，请重试")


@app.command()
def version():
    """显示版本信息"""
    print_banner()
    if HAS_RICH:
        console.print("[bold]版本:[/bold] 0.1.0")
        console.print("[bold]品牌:[/bold] Gewis Lab - TJCU")
        console.print("[bold]用途:[/bold] For TonyPi")
    else:
        print("版本: 0.1.0")
        print("品牌: Gewis Lab - TJCU")
        print("用途: For TonyPi")


if __name__ == "__main__":
    app()
