import re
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
from ..core.servo_map import servo_table, usage_text, TOTAL_SERVOS
from ..feedback.interface import HumanFeedbackInterface, FeedbackMode
from ..feedback.types import HumanFeedback, DIRECTION_BIAS_LEVELS, OptimizationWeights
from ..feedback.laya_parser import LayaFeedbackParser
from ..feedback.cloud_llm import CloudLLM, wrap_as_laya_result
from ..models.surrogate import RewardComputer
from ..optimizer.prior import PriorBuilder
from ..optimizer.optimizer import BayesianOptimizer
from ..storage.database import ExperimentDatabase
from ..storage.config import Config

app = typer.Typer(add_completion=False, help="Gewis Lab - Interactive Learning CLI for TonyPi")

# 最优动作组的唯一落盘路径 (optimizer.run() 与命令行/菜单共用, 避免两份文件分叉)
BEST_ACTION_PATH = ".tonypi/outputs/best_action.d6a"

DIRECTION_MIN, DIRECTION_MAX = 0, 20      # --direction 的合法区间 (10 = 直行)
WEIGHT_FIELDS = ("stability", "straightness", "speed")
STRATEGIES = ("ei", "ucb", "thompson")

_RICH_TAG = re.compile(r"\[/?[a-zA-Z#][^\]]*\]")


class _ExitSession(Exception):
    """交互会话收到 Ctrl-C / Ctrl-D: 统一收尾后退出"""


def _abort_cls():
    """typer.exceptions.Abort —— rich Prompt 在 EOF/Ctrl-C 时抛的就是它"""
    try:
        from typer.exceptions import Abort
        return Abort
    except Exception:
        return ()


_Abort = _abort_cls()


def parse_preference(raw: str) -> Optional[str]:
    """把 'a' / 'A更稳,B偏左' / '差不多' 归一成 'A' | 'B' | 'same'; 看不懂返回 None"""
    text = (raw or "").strip().lower()
    if not text:
        return "same"
    if text in ("a", "b"):
        return text.upper()
    if text in ("s", "same", "一样", "差不多", "相同", "平手"):
        return "same"

    # 谁被夸 / 谁被批评
    good = ("更稳", "更好", "更直", "不错", "好一点", "偏好", "选", "推荐", "强", "棒", "优秀")
    bad = ("偏左", "偏右", "打晃", "很晃", "拖地", "摔", "差", "糟", "歪", "飘")
    a_score = b_score = 0
    for kw in good:
        a_score += 1 if f"a{kw}" in text.replace(" ", "") else 0
        b_score += 1 if f"b{kw}" in text.replace(" ", "") else 0
    for kw in bad:
        # "B偏左" = B 被批评 -> A 得分
        b_bad = f"b{kw}" in text.replace(" ", "")
        a_bad = f"a{kw}" in text.replace(" ", "")
        a_score += 1 if b_bad else 0
        b_score += 1 if a_bad else 0

    if a_score > b_score:
        return "A"
    if b_score > a_score:
        return "B"
    return "same"


def out(text: str):
    """统一输出: 有 rich 走标记, 无 rich 去标记 —— 保证两条路径都不静默"""
    if HAS_RICH:
        console.print(text)
    else:
        print(_RICH_TAG.sub("", text))


def ok(text: str):
    out(text if HAS_RICH else f"✓ {text}")


def warn(text: str):
    out(text if HAS_RICH else f"⚠ {text}")


def err(text: str):
    out(text if HAS_RICH else f"✗ {text}")


def die(text: str, code: int = 1):
    """打印后退出 (非 0)。所有失败路径都必须走它, 不许静默 exit"""
    err(text)
    raise typer.Exit(code)


def parse_direction(raw: str) -> Optional[int]:
    """'0'-'20' -> -10..+10; 越界/非数字返回 None (调用方提示后重试)"""
    try:
        value = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return None
    if not (DIRECTION_MIN <= value <= DIRECTION_MAX):
        return None
    return value - 10


def direction_label(bias: Optional[int]) -> str:
    """-10..+10 -> 中文标签; 越界先钳位, 绝不再抛 IndexError"""
    if bias is None:
        return "未设置"
    return DIRECTION_BIAS_LEVELS[max(-10, min(10, int(bias))) + 10]


def parse_float(raw: str, lo: float, hi: float) -> Optional[float]:
    """浮点区间解析, 越界/非数字返回 None"""
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not (lo <= value <= hi):
        return None
    return value


def apply_weights(spec: str) -> Optional[str]:
    """把 'stability=0.5,straightness=0.3' 应用到 OptimizationWeights, 返回错误信息或 None"""
    weights = OptimizationWeights()
    for part in [p.strip() for p in spec.split(',') if p.strip()]:
        if '=' not in part:
            return f"权重格式错误: '{part}' (应为 key=value)"
        key, value = part.split('=', 1)
        key = key.strip()
        if key not in WEIGHT_FIELDS:
            return f"未知权重字段: '{key}' (可用: {', '.join(WEIGHT_FIELDS)})"
        try:
            setattr(weights, key, float(value))
        except ValueError:
            return f"权重值不是数字: '{part}'"
    total = weights.stability + weights.straightness + weights.speed
    if total <= 0:
        return "权重和必须为正"
    if abs(total - 1.0) > 1e-6:
        # 不报错: RewardComputer 内部会归一化; 只提示, 避免用户误以为没有归一化
        warn(f"提示: 权重和={total:.2f} (非 1.0), 奖励计算时会自动归一化")
    if 'speed' in spec:
        warn("提示: speed 暂无线信号来源, RewardComputer 会忽略该项 (见 models/surrogate.py)")
    return weights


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
    base_action: Optional[str] = typer.Option(None, "--base", "-b", help="基准动作d6a文件"),
    force: bool = typer.Option(False, "--force", help="强制重新初始化"),
    robot: Optional[str] = typer.Option(None, "--robot", help="机器人编号/序列号 (多机标定时区分数据)"),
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
    if robot:
        # 多机个体差异: 机器人身份写入配置 (数据目录隔离的依据)
        try:
            config.robot_id = robot
        except Exception:
            pass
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
        console.print(f"[bold]格式:[/bold] {stats.get('format', '?')}  "
                      f"[bold]帧数:[/bold] {stats['frame_count']}  "
                      f"[bold]舵机数:[/bold] {stats['servo_count']}")
        if 'total_time_ms' in stats:
            console.print(f"[bold]总时长:[/bold] {stats['total_time_ms']:.0f} ms  "
                          f"[bold]帧间隔:[/bold] {stats.get('mean_frame_time_ms', 0):.0f} ms")

        table = Table(title="关键统计", show_header=True)
        table.add_column("指标", style="cyan")
        table.add_column("值", style="yellow")

        table.add_row("右髋屈伸均值 (ID3)", f"{stats.get('right_hip_pitch_mean', 0):.2f}")
        table.add_row("左髋屈伸均值 (ID11)", f"{stats.get('left_hip_pitch_mean', 0):.2f}")
        table.add_row("髋不对称度 (bias来源)", f"{stats.get('hip_asymmetry', 0):.2f}")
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
        out("[yellow]进入循环评估模式，输入 'q' 退出[/yellow]" if HAS_RICH
            else "进入循环评估模式，输入 'q' 退出")
        done = 0
        try:
            while True:
                try:
                    if HAS_RICH:
                        console.print("")
                        d6a_path = Prompt.ask("[bold cyan]请输入d6a文件路径 (或 'q' 退出)[/bold cyan]")
                    else:
                        d6a_path = input("请输入d6a文件路径 (或 'q' 退出): ")
                except (EOFError, KeyboardInterrupt):
                    break

                if d6a_path.lower() in ['q', 'quit', 'exit']:
                    break

                if not d6a_path.strip():
                    continue

                if do_eval(d6a_path):
                    done += 1
        finally:
            ok("评估会话结束")
            out(f"  本次评估: {done} 个文件 | 累计反馈: {len(ExperimentDatabase().get_feedback_history())} 条")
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
        '右髋均值': f"{stats_a.get('right_hip_mean', 0):.2f}",
        '髋不对称度': f"{stats_a.get('hip_asymmetry', 0):.2f}"
    }

    concept_b = {
        '文件': Path(file_b).name,
        '帧数': stats_b.get('frame_count', 0),
        '左髋均值': f"{stats_b.get('left_hip_mean', 0):.2f}",
        '右髋均值': f"{stats_b.get('right_hip_mean', 0):.2f}",
        '髋不对称度': f"{stats_b.get('hip_asymmetry', 0):.2f}"
    }

    # 输入提示里的 EOF/Ctrl-C: 直接放出去 typer 只会打印一句 "Aborted.",
    # 用户看不出是"没录上"还是"崩了"。这里明确告知, 且不写任何反馈。
    try:
        feedback_a, feedback_b = ui.get_comparison_feedback(
            Path(file_a).name,
            Path(file_b).name,
        concept_a,
        concept_b
    )
    except (EOFError, KeyboardInterrupt):
        warn("输入已关闭, 本次未记录任何反馈")
        raise typer.Exit(1)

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

    # 入库前先校验: 越界值一旦写进 database.json 就会污染 GP 训练集
    if not (DIRECTION_MIN <= direction <= DIRECTION_MAX):
        die(f"方向越界: {direction} (应在 {DIRECTION_MIN}-{DIRECTION_MAX}, 10=直行)")
    if stability is not None and not (0.0 <= stability <= 1.0):
        die(f"稳定性越界: {stability} (应在 0.0-1.0)")

    reward = RewardComputer.compute_multi_objective_reward(
        direction_bias=feedback.direction_bias,
        stability=feedback.stability
    )

    db = ExperimentDatabase()
    db.add_feedback(feedback.to_dict())

    ok("反馈已记录")
    out(f"  方向: {direction_label(feedback.direction_bias)}")
    if stability:
        out(f"  稳定性: {stability:.2f}")
    out(f"  奖励: {reward:.4f}")


@app.command()
def weight(
    d6a_file: str = typer.Argument(..., help="d6a文件路径"),
    adjustment: float = typer.Option(1.0, help="权重调整 0.5-2.0")
):
    """
    标记d6a权重 (仅记录: 当前版本不影响先验/优化)
    """
    print_banner()

    if not Path(d6a_file).exists():
        die(f"文件不存在: {d6a_file}")
    if not (0.5 <= adjustment <= 2.0):
        die(f"权重越界: {adjustment} (应在 0.5-2.0)")

    feedback = HumanFeedback(action_id=d6a_file)
    feedback.weight_adjustment = adjustment
    feedback.notes = "权重标记"

    db = ExperimentDatabase()
    db.add_feedback(feedback.to_dict())

    ok("权重已标记")
    out(f"  文件: {d6a_file}")
    out(f"  权重: {adjustment}")
    warn("权重仅记录到数据库, 尚未接入先验统计与优化 (功能未接线)")
    out("  [dim]先验权重由 tonypi scan 扫描的 108 个官方动作组统计决定[/dim]")


@app.command()
def optimize(
    base_action: Optional[str] = typer.Option(None, "--base", help="基准动作d6a文件 (缺省用 init 时的配置)"),
    max_iter: int = typer.Option(20, help="最大迭代次数"),
    strategy: str = typer.Option("thompson", help="优化策略: ei/ucb/thompson"),
    weights: Optional[str] = typer.Option(None, help="权重, e.g., stability=0.5,straightness=0.3,speed=0.2"),
    priors: Optional[str] = typer.Option(None, help="先验文件路径")
):
    """
    启动优化循环 (每轮生成 A/B 候选, 支持自然语言反馈)
    """
    print_banner()

    if base_action is None:
        base_action = Config.load().base_action
    if not base_action or not Path(base_action).exists():
        die("未指定基准动作: 用 --base <d6a> 或 tonypi init --base <d6a>")

    opt_weights = OptimizationWeights()
    if weights:
        applied = apply_weights(weights)
        if isinstance(applied, str):
            die(f"权重错误: {applied}")
        opt_weights = applied

    if strategy not in STRATEGIES:
        die(f"未知优化策略: '{strategy}' (可用: {', '.join(STRATEGIES)})")

    prior_builder = None
    if priors:
        if not Path(priors).exists():
            die(f"先验文件不存在: {priors} (用 tonypi scan <目录> 生成)")
        prior_builder = PriorBuilder()
        prior_builder.load(priors)

    action_space = ActionSpace(base_action)
    optimizer = BayesianOptimizer(
        action_space=action_space,
        weights=opt_weights,
        prior_builder=prior_builder
    )

    out("[cyan]开始优化...[/cyan]" if HAS_RICH else "开始优化...")
    out(f"  基准: {base_action}")
    out(f"  策略: {strategy}")
    out(f"  权重: stability={opt_weights.stability}, "
        f"straightness={opt_weights.straightness}, speed={opt_weights.speed}")
    out(f"  最大迭代: {max_iter}")

    best_concept, best_reward = optimizer.run(
        max_iter=max_iter,
        strategy=strategy,
        show_progress=True
    )

    if best_concept is not None:
        best_path = BEST_ACTION_PATH
        action_space.concept_to_d6a(best_concept, best_path)

        out("\n[bold green]✓ 优化完成![/bold green]" if HAS_RICH else "\n✓ 优化完成!")
        out(f"  最优奖励: {best_reward:.4f}")
        out(f"  最优概念: {optimizer.action_space.concept_to_dict(best_concept)}")
        out(f"  输出文件: {best_path}")
    else:
        warn("未能找到有效解")


@app.command()
def analyze(
    show_history: bool = typer.Option(False, help="显示历史记录"),
    predict: bool = typer.Option(True, help="显示预测"),
    report: bool = typer.Option(False, "--report", help="用云端 LLM 生成中文调机报告 (需 .env 配 key)"),
):
    """
    分析当前优化状态 (--report 生成云端调机报告)
    """
    print_banner()

    db = ExperimentDatabase()
    stats = db.get_statistics()

    if report:
        cloud = CloudLLM()
        if not cloud.available:
            if HAS_RICH:
                console.print(f"[yellow]{cloud.status()}[/yellow]")
                console.print("[dim]配置: 项目根创建 .env, 写入 TONYPI_LLM_API_KEY=sk-xxx[/dim]")
            else:
                print(cloud.status())
            raise typer.Exit(1)
        text = cloud.build_report(stats, db.get_feedback_history(), db.get_best_action())
        if text is None:
            if HAS_RICH:
                console.print("[red]✗ 报告生成失败 (检查网络/KEY)[/red]")
            else:
                print("报告生成失败")
            raise typer.Exit(1)
        if HAS_RICH:
            console.print(f"[bold cyan]调机报告 ({cloud.model})[/bold cyan]")
            console.print(text)
        else:
            print(text)
        return

    if HAS_RICH:
        console.print("[bold]数据库统计:[/bold]")
        console.print(f"  实验总数: {stats['total_experiments']}")
        console.print(f"  反馈总数: {stats['total_feedback']}")
        console.print(f"  有最优解: {'是' if stats['has_best'] else '否'}")
        best = db.get_best_action()
        if best:
            console.print(f"  最优奖励: {best.get('reward')}")
            console.print(f"  最优概念: {best.get('concept')}")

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
    concept_vector: str = typer.Argument(..., help="概念向量 JSON, e.g., '[0.0, 1.0, 1.0, 1.0, 1.0]'"),
    base_action: str = typer.Option(..., "--base", help="基准动作d6a文件"),
    output: str = typer.Option("output.d6a", "--output", "-o", help="输出文件")
):
    """
    导出动作组
    """
    import json

    try:
        concept = json.loads(concept_vector)
    except Exception as e:
        die(f"概念向量解析错误: {e}")

    if not isinstance(concept, (list, tuple)):
        die(f"概念向量应为数组, 收到: {type(concept).__name__}")
    if len(concept) != 5:
        die(f"概念向量必须 5 维, 收到 {len(concept)} 个: {concept}\n"
            "  顺序: [bias_correction, symmetry_factor, step_amplitude, stability_margin, time_scale]")

    import numpy as _np
    try:
        concept = _np.array([float(v) for v in concept], dtype=float)
    except (TypeError, ValueError) as e:
        die(f"概念向量含非数值元素: {e}")

    if not _np.all(_np.isfinite(concept)):
        die("概念向量含 inf/nan")

    if not Path(base_action).exists():
        die(f"基准动作文件不存在: {base_action}")

    action_space = ActionSpace(base_action)
    action_space.concept_to_d6a(concept, output)

    ok(f"动作组已导出: {output}")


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
    config = Config.load()
    optimizer = None

    def show_menu():
        if HAS_RICH:
            console.print("")
            console.print("[bold cyan]╭──────────────────────────────────────────────╮[/bold cyan]")
            console.print("[bold cyan]│[/bold cyan]        TonyPi 交互式菜单 (laya + BO)         [bold cyan]│[/bold cyan]")
            console.print("[bold cyan]╰──────────────────────────────────────────────╯[/bold cyan]")
            console.print("[0] 自然语言反馈 (中文描述, laya 本地解析)")
            console.print("[1] 评估动作组")
            console.print("[2] 对比动作组 (a/b/s 或直接描述: A更稳,B偏左)")
            console.print("[3] 提供方向反馈")
            console.print("[4] 标记权重 (仅记录, 暂不影响先验)")
            console.print("[5] 启动优化循环")
            console.print("[6] 查看当前状态")
            console.print("[7] 扫描d6a目录构建先验")
            console.print("[8] 导出最佳动作组 (写文件)")
            console.print("[9] 舵机 ID 映射表")
            console.print("[q] 退出")
            console.print("")
        else:
            print("")
            print("=== TonyPi 交互式菜单 (laya + BO) ===")
            print("[0] 自然语言反馈 (中文描述, laya 本地解析)")
            print("[1] 评估动作组")
            print("[2] 对比动作组 (a/b/s 或直接描述)")
            print("[3] 提供方向反馈")
            print("[4] 标记权重 (仅记录, 暂不影响先验)")
            print("[5] 启动优化循环")
            print("[6] 查看当前状态")
            print("[7] 扫描d6a目录构建先验")
            print("[8] 导出最佳动作组 (写文件)")
            print("[9] 舵机 ID 映射表")
            print("[q] 退出")
            print("")

    def ask(prompt: str, default: str = "") -> str:
        """统一输入: rich/纯文本两路; Ctrl-D/EOF 与 Ctrl-C 一律抛 _ExitSession"""
        try:
            if HAS_RICH:
                return Prompt.ask(prompt)
            return input(_RICH_TAG.sub("", prompt) + " ").strip()
        except EOFError:
            raise _ExitSession()
        except KeyboardInterrupt:
            raise _ExitSession()

    try:
        while True:
            show_menu()

            try:
                if HAS_RICH:
                    choice = Prompt.ask("[bold green]请选择[/bold green]")
                else:
                    choice = input("请选择: ").strip()
            except (EOFError, KeyboardInterrupt):
                # typer 在顶层把 EOFError 转成 Abort("Aborted.") 并 exit 1;
                # 在这里接住, 才能报告已入库条数再正常退出
                ok("会话结束")
                out(f"  已入库反馈: {len(db.get_feedback_history())} 条 -> {db.db_path}")
                break
                if choice.lower() in ['q', 'quit', 'exit']:
                    ok("再见!")
                    break

                if choice == '0':
                    # 自然语言反馈 (laya 本地 / 云端兜底)
                    line = ask("[bold cyan]用中文描述观察[/bold cyan]")
                    fpath = ask("[bold cyan]关联 d6a (可空, 回车跳过)[/bold cyan]")
                    if not line.strip():
                        continue
                    _do_chat(db, config, line, fpath or None, "auto", interactive=True)

                elif choice == '1':
                    d6a_path = ask("[bold cyan]请输入d6a文件路径[/bold cyan]")

                    if not Path(d6a_path).exists():
                        err(f"文件不存在: {d6a_path}")
                        continue

                    try:
                        reader = D6aReader(d6a_path)
                        stats = reader.get_statistics()
                    except Exception as e:
                        err(f"解析错误: {e}")
                        continue

                    out(f"[yellow]文件: {stats['file']}[/yellow]" if HAS_RICH else f"文件: {stats['file']}")
                    out(f"帧数: {stats['frame_count']}, 舵机数: {stats['servo_count']}")

                    feedback = HumanFeedback(action_id=d6a_path)

                    if HAS_RICH:
                        rating_str = Prompt.ask("[bold cyan]请评分 (1-5)[/bold cyan]", default="3")
                        direction_str = Prompt.ask("[bold cyan]请选择方向 (0-20, 0=偏左10, 10=直行, 20=偏右10)[/bold cyan]", default="10")
                    else:
                        rating_str = input("请评分 (1-5) [默认3]: ").strip() or "3"
                        direction_str = input("请选择方向 (0-20) [默认10]: ").strip() or "10"

                    rating = None
                    try:
                        rating = int(float(rating_str))
                    except (TypeError, ValueError):
                        err(f"评分不是数字: '{rating_str}' (应 1-5)")
                        continue
                    if not (1 <= rating <= 5):
                        err(f"评分越界: {rating} (应 1-5)")
                        continue

                    bias = parse_direction(direction_str)
                    if bias is None:
                        err(f"方向错误: '{direction_str}' (应 {DIRECTION_MIN}-{DIRECTION_MAX} 的整数)")
                        continue

                    feedback.rating = rating
                    feedback.direction_bias = bias

                    reward = RewardComputer.compute_multi_objective_reward(
                        rating=feedback.rating,
                        direction_bias=feedback.direction_bias
                    )

                    db.add_feedback(feedback.to_dict())

                    ok("评估完成")
                    out(f"  评分: {feedback.rating}/5")
                    out(f"  方向: {direction_label(feedback.direction_bias)}")
                    out(f"  综合奖励: {reward:.4f}")

                elif choice == '2':
                    file_a = ask("[bold cyan]请输入动作组A路径[/bold cyan]")
                    file_b = ask("[bold cyan]请输入动作组B路径[/bold cyan]")

                    missing = [f for f in (file_a, file_b) if not Path(f).exists()]
                    if missing:
                        err(f"文件不存在: {missing[0]}")
                        continue

                    try:
                        stats_a = D6aReader(file_a).get_statistics()
                        stats_b = D6aReader(file_b).get_statistics()
                    except Exception as e:
                        err(f"解析错误: {e}")
                        continue

                    for tag, f_, st in (("A", file_a, stats_a), ("B", file_b, stats_b)):
                        bias = st.get('hip_asymmetry', 0)
                        out(f"[yellow]{tag}: {Path(f_).name} (bias={bias:.2f})[/yellow]"
                            if HAS_RICH else f"{tag}: {Path(f_).name} (bias={bias:.2f})")

                    # a/b/s 或自然语言: "A更稳,B偏左" / "B好一点" / "差不多"
                    pref = ask("[bold cyan]哪个更好? (a/b/s 或直接描述, 默认s)[/bold cyan]")
                    key = parse_preference(pref)
                    if key is None:
                        err(f"无法理解偏好: '{pref}' (输入 a/b/s, 或描述如 'A更稳,B偏左')")
                        continue

                    preference_map = {'A': 'A_preferred', 'B': 'B_preferred', 'same': 'same'}
                    fb_a = HumanFeedback(action_id=file_a, preference=preference_map[key])
                    fb_b = HumanFeedback(action_id=file_b, preference=preference_map[key])

                    db.add_feedback(fb_a.to_dict())
                    db.add_feedback(fb_b.to_dict())

                    ok(f"对比完成: {preference_map[key]}")


                elif choice == '3':
                    d6a_path = ask("[bold cyan]请输入d6a文件路径[/bold cyan]")
                    direction_str = ask("[bold cyan]方向 (0-20, 0=偏左10, 10=直行, 20=偏右10)[/bold cyan]")
                    stability_str = ask("[bold cyan]稳定性 (0.0-1.0, 可跳过)[/bold cyan]")

                    if not Path(d6a_path).exists():
                        err(f"文件不存在: {d6a_path}")
                        continue

                    bias = parse_direction(direction_str)
                    if bias is None:
                        err(f"方向错误: '{direction_str}' (应 {DIRECTION_MIN}-{DIRECTION_MAX} 的整数)")
                        continue

                    stab = None
                    if stability_str.strip():
                        stab = parse_float(stability_str, 0.0, 1.0)
                        if stab is None:
                            err(f"稳定性错误: '{stability_str}' (应 0.0-1.0)")
                            continue

                    feedback = HumanFeedback(action_id=d6a_path)
                    feedback.direction_bias = bias
                    feedback.stability = stab

                    reward = RewardComputer.compute_multi_objective_reward(
                        direction_bias=feedback.direction_bias,
                        stability=feedback.stability
                    )

                    db.add_feedback(feedback.to_dict())

                    ok(f"反馈已记录: {direction_label(feedback.direction_bias)}")
                    out(f"  奖励: {reward:.4f}")


                elif choice == '4':
                    d6a_path = ask("[bold cyan]请输入d6a文件路径[/bold cyan]")
                    adj_str = ask("[bold cyan]权重调整 (0.5-2.0, 1.0=不变)[/bold cyan]")

                    if not Path(d6a_path).exists():
                        err(f"文件不存在: {d6a_path}")
                        continue

                    adj = parse_float(adj_str, 0.5, 2.0)
                    if adj is None:
                        err(f"权重错误: '{adj_str}' (应 0.5-2.0)")
                        continue

                    feedback = HumanFeedback(action_id=d6a_path)
                    feedback.weight_adjustment = adj
                    feedback.notes = "权重标记"
                    db.add_feedback(feedback.to_dict())

                    ok(f"权重已标记: {adj}")
                    warn("权重仅记录到数据库, 尚未接入先验统计与优化 (功能未接线)")


                elif choice == '5':
                    base_action = ask("[bold cyan]请输入基准d6a文件路径[/bold cyan]")
                    max_iter_str = ask("[bold cyan]最大迭代次数[/bold cyan]") or "10"
                    strategy = ask("[bold cyan]优化策略 (ei/ucb/thompson)[/bold cyan]") or "ei"

                    if not Path(base_action).exists():
                        err(f"文件不存在: {base_action}")
                        continue

                    try:
                        max_iter = int(float(max_iter_str))
                    except (TypeError, ValueError):
                        err(f"迭代次数不是数字: '{max_iter_str}'")
                        continue
                    if not (1 <= max_iter <= 200):
                        err(f"迭代次数越界: {max_iter} (应 1-200)")
                        continue

                    if strategy not in STRATEGIES:
                        err(f"未知优化策略: '{strategy}' (可用: {', '.join(STRATEGIES)})")
                        continue

                    opt_weights = OptimizationWeights()
                    weights_str = ask("[bold cyan]目标权重 (stability=0.5,straightness=0.3,speed=0.2, 可跳过)[/bold cyan]")
                    if weights_str.strip():
                        applied = apply_weights(weights_str)
                        if isinstance(applied, str):
                            err(f"权重错误: {applied}")
                            continue
                        opt_weights = applied

                    action_space = ActionSpace(base_action)
                    optimizer = BayesianOptimizer(
                        action_space=action_space,
                        weights=opt_weights
                    )

                    out("[cyan]开始优化...[/cyan]" if HAS_RICH else "开始优化...")

                    best_concept, best_reward = optimizer.run(
                        max_iter=max_iter,
                        strategy=strategy,
                        show_progress=True
                    )

                    if best_concept is not None:
                        best_path = BEST_ACTION_PATH
                        action_space.concept_to_d6a(best_concept, best_path)

                        out("\n[bold green]✓ 优化完成![/bold green]" if HAS_RICH
                            else "\n✓ 优化完成!")
                        out(f"  最优奖励: {best_reward:.4f}")
                        out(f"  输出文件: {best_path}")
                    else:
                        warn("未能找到有效解")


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
                    if exclude_input.strip():
                        # 编号是 1-based; 非法/越界一律显式提示, 绝不再静默排除或崩 shell
                        parsed = []
                        for tok in exclude_input.split(','):
                            tok = tok.strip()
                            if not tok:
                                continue
                            try:
                                parsed.append(int(float(tok)))
                            except ValueError:
                                warn(f"忽略非数字编号: '{tok}'")

                        lo, hi = 1, len(all_priors)
                        bad = [x for x in parsed if not (lo <= x <= hi)]
                        if bad:
                            warn(f"忽略越界编号: {bad} (有效范围 {lo}-{hi})")

                        keep_idx = {x - 1 for x in parsed if lo <= x <= hi}
                        if keep_idx:
                            excluded_names = sorted(all_priors[i]['file_name'] for i in keep_idx)
                            priors = [p for i, p in enumerate(all_priors) if i not in keep_idx]
                            if not priors:
                                warn("排除了全部文件, 已恢复为保留全部")
                                priors = all_priors
                            else:
                                warn(f"已排除 {len(excluded_names)} 个文件: {', '.join(excluded_names[:5])}"
                                     + (" ..." if len(excluded_names) > 5 else ""))

                    builder.priors = priors

                    out(f"\n[bold]最终保留 {len(priors)} 个文件构建先验[/bold]"
                        if HAS_RICH else f"\n最终保留 {len(priors)} 个文件构建先验")

                    stats = builder.get_prior_statistics()

                    if stats['count'] == 0:
                        warn("未构建任何先验 (目录下没有可用的 d6a)")
                        warn("  该空先验已被丢弃, 不会写入 database.json —— 之前的优化不会拿到空先验")

                    out("\n[green]✓ 先验统计[/green]" if HAS_RICH else "\n✓ 先验统计")
                    out(f"  样本数量: {stats['count']}")
                    out(f"  平均偏移: {stats['bias_mean']:.4f}")
                    out(f"  偏移标准差: {stats['bias_std']:.4f}")

                elif choice == '8':
                    # 真正写出文件: 优先内存中的最优概念, 其次数据库记录
                    concept_vec = None
                    base_for_export = None

                    if optimizer is not None and optimizer.best_concept is not None:
                        concept_vec = optimizer.best_concept
                        base_for_export = optimizer.action_space.base_action_path
                    else:
                        best_rec = db.get_best_action()
                        if best_rec and best_rec.get('concept'):
                            concept_vec = best_rec.get('concept')
                            base_for_export = config.base_action
                            # 数据库里存的是 optimizer 的唯一落盘路径, 与 shell[8] 默认值一致
                            if best_rec.get('path'):
                                out(f"[dim]数据库记录的最优文件: {best_rec['path']}[/dim]"
                                    if HAS_RICH else f"数据库记录的最优文件: {best_rec['path']}")

                    if concept_vec is None:
                        warn("暂无最优解 — 请先运行优化 (选项5)")
                        continue

                    output = ask("[bold cyan]输出文件路径[/bold cyan]") or BEST_ACTION_PATH

                    try:
                        if isinstance(concept_vec, dict):
                            # dict 缺键时补默认值是静默错数据; 改为显式校验 5 个键
                            need = ('bias_correction', 'symmetry_factor', 'step_amplitude',
                                    'stability_margin', 'time_scale')
                            missing = [k for k in need if k not in concept_vec]
                            if missing:
                                err(f"最优概念缺字段: {missing} (需要 {list(need)})")
                                continue
                            import numpy as _np
                            concept_vec = _np.array([float(concept_vec[k]) for k in need])

                        if base_for_export is None or not Path(base_for_export).exists():
                            err(f"找不到基准动作文件: {base_for_export!r} (运行过优化或 tonypi init --base <d6a>)")
                            continue

                        space = ActionSpace(base_for_export)
                        space.concept_to_d6a(concept_vec, output)
                        # 验证产物是 SQLite 真机格式
                        data = D6aReader(output).read()
                        ok(f"动作组已导出: {output}")
                        out(f"  格式: {data['format']}  帧数: {data['frame_count']}  (真机可直接使用)")
                    except Exception as e:
                        err(f"导出失败: {e}")


                elif choice == '9':
                    if HAS_RICH:
                        table = Table(title="TonyPi 舵机映射")
                        for h in ("ID", "name", "中文", "组", "概念空间作用"):
                            table.add_column(h)
                        for row in servo_table():
                            table.add_row(row[0], row[1], row[2], row[3], row[5])
                        console.print(table)
                    else:
                        for row in servo_table():
                            print(" | ".join(row))

                else:
                    if HAS_RICH:
                        console.print("[yellow]无效选择，请重试[/yellow]")
                    else:
                        print("无效选择，请重试")


    except (_ExitSession, _Abort):
        # Ctrl-C / Ctrl-D: 报告已入库条数再退出, 而不是 rich 直接 Aborted.
        n = 0
        try:
            n = len(db.get_feedback_history())
        except Exception:
            pass
        ok("会话结束")
        out(f"  已入库反馈: {n} 条 -> {db.db_path}")

@app.command()
def chat(
    text: Optional[str] = typer.Argument(None, help="自然语言观察, 如: 左腿拖地, 转弯打晃"),
    file: Optional[str] = typer.Option(None, "--file", "-f", help="关联的 d6a 文件"),
    engine: str = typer.Option("auto", help="解析引擎: auto/laya/cloud/manual"),
):
    """
    自然语言反馈: 中文描述 -> laya 本地解析(低置信走云端) -> 结构化入库
    不带 text 时进入交互模式
    """
    print_banner()

    db = ExperimentDatabase()
    config = Config.load()

    # 交互模式
    if text is None:
        out("[yellow]自然语言反馈模式 (输入 q 退出)[/yellow]" if HAS_RICH
            else "自然语言反馈模式 (输入 q 退出)")
        out("[dim]示例: 左腿拖地走得偏左 / 转弯很晃差点摔 / 还行,比上次直[/dim]"
            if HAS_RICH else "示例: 左腿拖地走得偏左 / 转弯很晃差点摔 / 还行,比上次直")
        saved = 0
        try:
            while True:
                try:
                    if HAS_RICH:
                        line = Prompt.ask("[bold cyan]观察[/bold cyan]")
                    else:
                        line = input("观察: ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if line.lower() in ('q', 'quit', 'exit'):
                    break
                if line.strip():
                    if _do_chat(db, config, line, file, engine, interactive=True):
                        saved += 1
        finally:
            ok("会话结束")
            out(f"  本次入库: {saved} 条 | 累计: {len(db.get_feedback_history())} 条")
        return

    # 变量名不能叫 ok/out/err/warn: 那几个是模块级输出助手, 一旦同名赋值就变局部变量,
    # 上面 finally 里的 ok("会话结束") 会 UnboundLocalError
    ok_res = _do_chat(db, config, text, file, engine, interactive=False)
    if not ok_res:
        raise typer.Exit(1)


def _do_chat(db, config, text: str, file: Optional[str], engine: str,
             interactive: bool = False) -> bool:
    """执行一次自然语言反馈解析与入库"""
    # 确定关联动作: 不再造假路径 "manual/unsaved.d6a" 污染 analyze 的文件名统计
    action_id = file or config.base_action or "(未关联动作组)"
    if file and not Path(file).exists():
        err(f"文件不存在: {file}")
        return False

    parser = LayaFeedbackParser()
    cloud = CloudLLM()
    res = None
    source = ""

    if engine in ("auto", "laya"):
        avail, msg = parser.available()
        if avail:
            res = parser.parse(text, mode="single")
            source = "laya"
            if res.error:
                res = None
        elif engine == "laya":
            if HAS_RICH:
                console.print(f"[red]✗ laya 不可用: {msg}[/red]")
            return False

    # 低置信 / laya 失败 -> 云端兜底
    if (res is None or res.needs_confirmation) and engine in ("auto", "cloud"):
        if cloud.available:
            try:
                ans = cloud.parse_feedback(text, mode="single")
            except Exception as e:
                # 与 interface.py 的宽捕获保持一致: 云端炸了走本地/manual, 不裸崩
                ans = None
                warn(f"云端解析异常: {e.__class__.__name__}: {e}")
            if ans and ans.get("answers"):
                cloud_res = wrap_as_laya_result(ans)
                cloud_res.text = text
                # 云端结果置信标称高, 仅当 laya 完全失败或云端更可用时采用
                if res is None or res.error or (cloud_res.min_confidence > res.min_confidence):
                    res, source = cloud_res, "cloud"

    if res is None:
        # 最终降级: 交互式手动补充
        if HAS_RICH:
            console.print("[yellow]自动解析不可用, 请手动输入[/yellow]")
        else:
            print("自动解析不可用, 请手动输入")
        res = _manual_fallback(text)
        source = "manual"
        if res is None:
            return False

    feedback = LayaFeedbackParser.to_feedback(action_id, res, source=source)

    if HAS_RICH:
        console.print(LayaFeedbackParser.format_result(res))

    # 置信度低 -> 人工确认 (仅交互模式; 非交互直接采纳并标注)
    if res.needs_confirmation or source == "manual":
        if interactive:
            try:
                if HAS_RICH:
                    d = Prompt.ask("[bold cyan]方向确认 (-10..+10, 0=直行)[/bold cyan]",
                                   default=str(feedback.direction_bias or 0))
                    s = Prompt.ask("[bold cyan]稳定度 0-1[/bold cyan]",
                                   default=str(feedback.stability or 0.5))
                else:
                    d = input(f"方向确认 (-10..+10) [{feedback.direction_bias}]: ").strip() \
                        or str(feedback.direction_bias or 0)
                    s = input(f"稳定度 0-1 [{feedback.stability}]: ").strip() \
                        or str(feedback.stability or 0.5)
                feedback.direction_bias = int(float(d))
                feedback.stability = float(s)
            except Exception:
                pass
            feedback.notes = (feedback.notes or "") + " [低置信已人工确认]"
        else:
            feedback.notes = (feedback.notes or "") + " [低置信自动采纳 p=%.2f]" % res.min_confidence

    reward = RewardComputer.compute_multi_objective_reward(
        rating=feedback.rating,
        direction_bias=feedback.direction_bias,
        stability=feedback.stability,
        fell_down=feedback.fell_down,
    )
    db.add_feedback(feedback.to_dict())

    if HAS_RICH:
        console.print(f"[green]✓ 已入库[/green] (engine={source})")
        console.print(f"  动作: {Path(action_id).name}")
        console.print(f"  评分: {feedback.rating}/5  方向: "
                      f"{DIRECTION_BIAS_LEVELS[(feedback.direction_bias or 0) + 10]}  "
                      f"稳定: {feedback.stability}  摔倒: {feedback.fell_down}")
        console.print(f"  奖励: {reward:.4f}")
        if feedback.notes:
            note = feedback.notes
            # 截断要标出来: 直接 [:100] 会切在括号中间, 看着像 bug
            shown = note if len(note) <= 100 else note[:99] + "…"
            console.print(f"  备注: {shown}")
    else:
        print(f"已入库 engine={source} rating={feedback.rating} "
              f"dir={feedback.direction_bias} reward={reward:.4f}")
    return True


def _manual_fallback(text: str):
    """laya 与云端都不可用时的最小手动路径 (仍记录原文)"""
    try:
        from ..feedback.laya_parser import ParseResult
        res = ParseResult(text=text)
        res.answers = {
            "direction": {"type": "choice", "choice": "straight", "answer_confidence": 0.5},
            "severity": {"type": "score", "score": 1.0,
                         "legend": {"0": "轻微", "1": "中等", "2": "严重"},
                         "answer_confidence": 0.5},
            "stability": {"type": "score", "score": 1.0,
                          "legend": {"0": "平稳", "1": "略晃", "2": "很晃",
                                     "3": "站立困难或要摔倒"},
                          "answer_confidence": 0.5},
            "fell_down": {"type": "noul", "noul": 0.0, "answer_confidence": 0.5},
        }
        res.confidences = {k: 0.5 for k in res.answers}
        res.min_confidence = 0.5
        res.needs_confirmation = True
        res.model_used = "manual-default"
        return res
    except Exception:
        return None


@app.command()
def servos():
    """显示 16 舵机 ID 映射、用途与概念空间作用"""
    print_banner()
    if HAS_RICH:
        table = Table(title=f"TonyPi 舵机映射 (d6a ServoN 列 = ID N, 共 {TOTAL_SERVOS} 列)")
        for h in ("ID", "name", "中文", "组", "自由度", "概念空间作用"):
            table.add_column(h)
        for row in servo_table():
            table.add_row(*row)
        console.print(table)
        console.print("")
        console.print(usage_text())
    else:
        for row in servo_table():
            print(" | ".join(row))
        print(usage_text())


@app.command()
def deploy(
    d6a_file: str = typer.Argument(..., help="要部署的 d6a 文件"),
    host: str = typer.Option("pi@192.168.1.100", help="树莓派地址"),
    remote_dir: str = typer.Option("/home/pi/TonyPi/ActionGroups", help="远端动作组目录"),
):
    """scp 部署 d6a 到树莓派 ActionGroups 目录"""
    print_banner()
    if not Path(d6a_file).exists():
        if HAS_RICH:
            console.print(f"[red]✗ 文件不存在: {d6a_file}[/red]")
        raise typer.Exit(1)

    import shutil as _shutil
    import subprocess
    if not _shutil.which("scp"):
        if HAS_RICH:
            console.print("[red]✗ 未找到 scp, 无法部署[/red]")
        raise typer.Exit(1)

    target = f"{host}:{remote_dir}/{Path(d6a_file).name}"
    if HAS_RICH:
        console.print(f"[cyan]scp {d6a_file} -> {target}[/cyan]")
    try:
        proc = subprocess.run(["scp", d6a_file, target], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        if HAS_RICH:
            console.print("[red]✗ scp 超时 (检查网络/机器人IP)[/red]")
        raise typer.Exit(1)

    if proc.returncode == 0:
        if HAS_RICH:
            console.print(f"[green]✓ 已部署到 {target}[/green]")
            console.print("[dim]在机器人 GUI 或动作组列表中刷新即可看到[/dim]")
    else:
        if HAS_RICH:
            console.print(f"[red]✗ scp 失败: {proc.stderr.strip()[:300]}[/red]")
        raise typer.Exit(1)


@app.command()
def version():
    """显示版本信息"""
    print_banner()
    if HAS_RICH:
        console.print("[bold]版本:[/bold] 0.2.0")
        console.print("[bold]品牌:[/bold] Gewis Lab - TJCU")
        console.print("[bold]用途:[/bold] For TonyPi")
        console.print("[bold]集成:[/bold] laya 决策模型 (本地) + 云端 LLM (可选)")
    else:
        print("版本: 0.2.0")
        print("品牌: Gewis Lab - TJCU")
        print("用途: For TonyPi")
        print("集成: laya 决策模型 (本地) + 云端 LLM (可选)")


if __name__ == "__main__":
    app()
