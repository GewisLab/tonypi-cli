# TonyPi Interactive Learning CLI - 开发文档

## 0. 品牌信息

**品牌**: Gewis Lab (小字: tjcu)
**主打**: For TonyPi

---

## 1. 项目概述

### 1.1 项目名称
**TonyPi Interactive Learning CLI** (简称 `tonypi-IL`)

### 1.2 核心目标
开发一个Windows命令行工具，通过少量人类反馈实现机器人行走动作的快速优化，解决小样本、过拟合、缺乏仿真环境等问题。

### 1.3 核心价值
```
当前流程: 人类反馈 → LLM推理 → 写代码 → 生成d6a → 测试 → 循环
优化后流程: 人类反馈 → Bayesian优化 → 直接生成d6a → 测试 → 循环
```

**关键改进：**
- 去掉"LLM写代码"环节，减少推理误差
- 引入概率模型处理小样本问题
- 显式建模不确定性，指导探索策略

---

## 2. 问题分析

### 2.1 当前痛点

| 问题 | 描述 | 影响 |
|------|------|------|
| 小样本困境 | 只有5-10次人类反馈就要收敛 | 过拟合风险高 |
| 无仿真环境 | 无法批量自动化测试 | 迭代成本高 |
| 高维动作空间 | 18舵机 × N帧 | 搜索复杂度指数级 |
| 稀疏奖励 | 人类反馈主观、二元 | 优化方向不明确 |
| LLM推理误差 | 代码生成可能有错 | 额外调试成本 |

### 2.2 数学建模

**动作空间：**
```
A = {a | a ∈ [200, 800]^(18×T)}  # 18个舵机，T帧
    ≈ 600^18×T  # 巨大搜索空间
```

**降维策略：**
```python
# 关键洞察：机器人的偏移主要由"左右不对称性"决定
a_reduced = [bias_direction, symmetry_score, step_amplitude, stability_score]
# 从18×T维 → 4维概念空间
```

**奖励函数：**
```python
# 人类提供: rating ∈ {1, 2, 3, 4, 5}
# 或比较: preference ∈ {A_preferred, B_preferred}

# 转换为隐式奖励:
reward = f(rating, direction_bias, stability)  # 需要设计
```

---

## 3. 系统架构

### 3.1 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        TonyPi IL CLI                            │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │   CLI UI     │  │   Storage    │  │   Surrogate Model    │   │
│  │  (Rich/Typer)│  │  (SQLite/JSON)│  │  (GP/PyMC)          │   │
│  └──────────────┘  └──────────────┘  └──────────────────────┘   │
│         │                  │                    │               │
│         ▼                  ▼                    ▼               │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │                   Core Optimizer                         │    │
│  │  ┌────────────┐  ┌─────────────┐  ┌────────────────┐  │    │
│  │  │ Acquisition │  │ Policy      │  │ Action        │  │    │
│  │  │ Function    │  │ Updater     │  │ Encoder/Decoder│  │    │
│  │  └────────────┘  └─────────────┘  └────────────────┘  │    │
│  └──────────────────────────────────────────────────────────┘    │
│                              │                                  │
│                              ▼                                  │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │              Action Group Generator                       │    │
│  │  - D6aWriter: 生成d6a文件                                │    │
│  │  - PriorBuilder: 从历史数据构建先验                      │    │
│  └──────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 核心模块

#### 3.2.1 动作空间定义 (ActionSpace)

```python
class ActionSpace:
    """动作空间定义"""

    # 连续参数空间
    servo_bounds = {
        'left_hip': (300, 700),      # 左髋
        'right_hip': (300, 700),     # 右髋
        'left_knee': (400, 800),     # 左膝
        'right_knee': (200, 600),    # 右膝
        # ... 其他舵机
    }

    # 关键调整维度 (降维后的概念空间)
    adjustment_dimensions = {
        'bias_correction': (-10, +10),     # 偏移矫正量
        'symmetry_factor': (0.8, 1.2),      # 对称性因子
        'step_amplitude': (0.9, 1.1),       # 步幅因子
        'stability_margin': (0.95, 1.05),    # 稳定性余量
    }

    # 离散化分辨率
    resolution = 5  # 舵机值步长
```

#### 3.2.2 代理模型 (SurrogateModel)

```python
class SurrogateModel(ABC):
    """代理模型基类"""

    @abstractmethod
    def fit(self, X, y):
        """从人类反馈学习"""
        pass

    @abstractmethod
    def predict(self, X):
        """预测奖励"""
        pass

    @abstractmethod
    def predict_with_uncertainty(self, X):
        """预测+不确定性"""
        pass


class GaussianProcessModel(SurrogateModel):
    """高斯过程模型"""

    def __init__(self, kernel='Matern52', noise=0.1):
        self.kernel = kernel
        self.noise = noise
        self.X_train = []
        self.y_train = []

    def fit(self, X, y):
        # 使用scikit-learn的GaussianProcessRegressor
        pass

    def predict_with_uncertainty(self, X):
        mean, std = self.model.predict(X, return_std=True)
        return mean, std


class EnsembleModel(SurrogateModel):
    """集成模型 - 应对小样本"""

    def __init__(self):
        self.models = [
            GaussianProcessModel(kernel='RBF'),
            GaussianProcessModel(kernel='Matern52'),
            BayesianLinearRegression(),
        ]

    def predict_with_uncertainty(self, X):
        # 聚合多个模型的预测
        # 模型 disagreement → 高不确定性
        pass
```

#### 3.2.3 采集函数 (AcquisitionFunction)

```python
class AcquisitionFunction(ABC):
    """采集函数基类"""

    @abstractmethod
    def evaluate(self, X_candidates, model, best_reward):
        """评估候选点"""
        pass


class UCB(AcquisitionFunction):
    """Upper Confidence Bound"""

    def __init__(self, beta=2.0):
        self.beta = beta

    def evaluate(self, X_candidates, model, best_reward):
        mean, std = model.predict_with_uncertainty(X_candidates)
        return mean + self.beta * std  # 探索-利用平衡


class ExpectedImprovement(AcquisitionFunction):
    """Expected Improvement"""

    def __init__(self, epsilon=0.01):
        self.epsilon = epsilon

    def evaluate(self, X_candidates, model, best_reward):
        mean, std = model.predict_with_uncertainty(X_candidates)
        improvement = best_reward - mean - self.epsilon
        z = improvement / (std + 1e-9)
        ei = improvement * norm.cdf(z) + std * norm.pdf(z)
        return ei


class ThompsonSampling(AcquisitionFunction):
    """Thompson采样 - 适合多模态"""

    def evaluate(self, X_candidates, model, best_reward):
        # 从后验分布采样
        sampled_reward = model.sample_posterior(X_candidates)
        return sampled_reward
```

#### 3.2.4 动作编解码 (ActionEncoder/Decoder)

```python
class ActionEncoder:
    """动作编码器: d6a → 概念空间"""

    def encode(self, d6a_file):
        """d6a文件 → 特征向量"""
        # 1. 解析d6a
        # 2. 计算关键统计量
        # 3. 映射到概念空间
        features = {
            'left_hip_avg': ...,
            'right_hip_avg': ...,
            'symmetry_score': ...,
            'step_frequency': ...,
        }
        return self.to_vector(features)


class ActionDecoder:
    """动作解码器: 概念空间 → d6a"""

    def __init__(self, base_action_path):
        self.base_action = self.load(base_action_path)

    def decode(self, concept_vector):
        """概念空间 → 修改后的d6a"""
        # 1. 提取调整量
        # 2. 应用到基准动作
        # 3. 生成新d6a
        pass

    def apply_adjustment(self, base_d6a, adjustment):
        """应用调整量"""
        # 对称性调整: 左髋+，右髋-
        # 步幅调整: 整体缩放
        # 稳定性调整: 减小极端值
        pass
```

#### 3.2.5 人类反馈接口 (HumanFeedbackInterface)

```python
class HumanFeedbackInterface:
    """人类反馈接口 - 支持多模式融合"""

    def __init__(self, ui: 'CLIUI'):
        self.ui = ui

    def get_feedback(self, action_A, action_B=None):
        """
        获取人类反馈

        支持四种模式:
        1. 绝对评分: [1-5] 分
        2. AB比较: 选择A/B/差不多
        3. 方向细粒度反馈: 偏左10~偏右10
        4. 权重标记: 指定某些d6a权重更高/更低
        """
        if action_B is None:
            return self._get_absolute_rating(action_A)
        else:
            return self._get_comparative_choice(action_A, action_B)

    def _get_absolute_rating(self, action):
        """绝对评分 1-5分"""
        # 显示动作统计信息
        # 等待用户输入 1-5
        pass

    def _get_comparative_choice(self, action_A, action_B):
        """相对比较 A vs B"""
        # 同时显示两个动作的统计信息
        # 用户选择 A / B / 差不多
        pass

    def _get_direction_feedback(self, action):
        """方向细粒度反馈"""
        # 用户描述: 偏左10/偏左9/.../偏左1/直行/偏右1/.../偏右9/偏右10
        # 共21个等级
        pass

    def _get_weight_feedback(self, d6a_id, weight_direction):
        """权重标记反馈"""
        # 用户标记: 这个d6a"好/差/权重高/权重低"
        # 影响先验分布
        pass


@dataclass
class HumanFeedback:
    """人类反馈数据结构"""
    action_id: str
    timestamp: datetime

    # 评分反馈
    rating: Optional[int] = None          # 1-5 分

    # 比较反馈
    preference: Optional[str] = None     # 'A' / 'B' / 'same'

    # 方向细粒度反馈
    # -10 到 +10 (负=偏左, 0=直行, 正=偏右)
    direction_bias: Optional[int] = None

    # 稳定性反馈
    stability: Optional[float] = None    # 0.0-1.0

    # 摔倒标记
    fell_down: bool = False

    # 权重标记 (影响先验)
    weight_adjustment: Optional[float] = None  # e.g., 1.5=权重更高, 0.5=权重更低

    # 备注
    notes: Optional[str] = None


# 方向细粒度常量
DIRECTION_BIAS_LEVELS = [
    '偏左10(严重左偏)', '偏左9', '偏左8', '偏左7', '偏左6',
    '偏左5', '偏左4', '偏左3', '偏左2', '偏左1(轻微左偏)',
    '直行',
    '偏右1(轻微右偏)', '偏右2', '偏右3', '偏右4', '偏右5',
    '偏右6', '偏右7', '偏右8', '偏右9', '偏右10(严重右偏)'
]
```

---

## 4. 功能模块

### 4.1 CLI命令设计

```bash
# 初始化项目 (扫描现有d6a构建先验)
tonypi init

# 评估动作组 (绝对评分)
tonypi eval <d6a_file> [--rating 1-5]

# 对比两个动作组 (AB比较)
tonypi compare <fileA> <fileB>

# 方向细粒度反馈
tonypi feedback <d6a_file> --direction <偏左10~偏右10>

# 标记d6a权重 (影响先验)
tonypi weight <d6a_file> --adjust <1.5|0.5>

# 启动优化循环 (可自定义目标权重)
tonypi optimize [--max-iter 20] [--strategy ei|ucb|thompson] [--weights stability=0.5,straightness=0.3,speed=0.2]

# 分析当前状态
tonypi analyze [--show-history] [--predict]

# 导出动作组
tonypi export <output_file>

# 扫描d6a目录，构建先验知识库
tonypi scan <d6a_directory>
```

### 4.2 核心命令详解

#### 4.2.1 `tonypi init`

```python
def init(base_action: str = None):
    """
    初始化项目

    步骤:
    1. 创建项目目录结构
    2. 扫描现有d6a文件作为先验知识
    3. 构建初始数据库
    4. 生成默认配置
    """
    # 目录结构:
    # .tonypi/
    #   ├── config.yaml          # 配置文件
    #   ├── database.json        # 历史记录
    #   ├── priors/              # 先验知识
    #   │   ├── left_bias_cases.json
    #   │   └── stable_cases.json
    #   └── outputs/             # 输出目录
    #       └── candidates/      # 候选动作组
```

#### 4.2.2 `tonypi optimize`

```python
def optimize(
    max_iter: int = 20,
    strategy: str = 'ei',  # ei/ucb/thompson
    weights: dict = None,  # 可自定义权重
):
    """
    启动优化循环

    流程:
    1. 加载历史数据和先验
    2. 初始化代理模型
    3. 进入迭代:
        a. 使用采集函数选择下一个候选 (AB两个)
        b. 人类测试两个动作，给出反馈
        c. 更新代理模型
        d. 检查收敛条件
    4. 输出最优动作组
    """
    # 默认权重: 稳定性 > 直线 > 速度
    if weights is None:
        weights = {'stability': 0.5, 'straightness': 0.3, 'speed': 0.2}

    # 采集函数选择
    if strategy == 'ei':
        acq = ExpectedImprovement()
    elif strategy == 'ucb':
        acq = UCB(beta=2.0)
    else:
        acq = ThompsonSampling()

    # 迭代优化
    for i in range(max_iter):
        # 1. 候选生成 (AB两个)
        candidate_A, candidate_B = propose_candidates(model, acq, n=2)

        # 2. 展示候选
        ui.display_candidates([candidate_A, candidate_B])

        # 3. 人类评估 (A/B/差不多)
        choice = ui.get_human_choice()

        # 4. 更新模型
        if choice == 'A':
            model.update(candidate_A, reward_high)
            model.update(candidate_B, reward_low)
        elif choice == 'B':
            model.update(candidate_A, reward_low)
            model.update(candidate_B, reward_high)
        else:  # 差不多
            model.update(candidate_A, reward_middle)
            model.update(candidate_B, reward_middle)

        # 5. 检查收敛
        if check_convergence(model):
            break

        # 6. 打印状态
        ui.print_progress(i, model.get_best(), model.get_uncertainty())
```

#### 4.2.3 `tonypi analyze`

```python
def analyze():
    """
    分析当前状态

    功能:
    1. 显示历史反馈曲线
    2. 显示模型预测+不确定性
    3. 敏感度分析: 哪些参数最影响结果
    4. 建议: 下一步探索方向
    """
    # 绘制学习曲线
    # 显示预测分布
    # 建议下一个测试点
```

---

## 5. 数据管理

### 5.1 数据库设计

```python
# database.json 结构
{
    "version": "1.0",
    "created_at": "2026-04-20T10:00:00",
    "base_action": "ultra_conservative_run.d6a",
    "experiments": [
        {
            "id": "exp_001",
            "timestamp": "2026-04-20T10:05:00",
            "action_file": "outputs/candidates/cand_001.d6a",
            "concept_vector": {
                "bias_correction": 2.5,
                "symmetry_factor": 1.02,
                "step_amplitude": 1.05,
                "stability_margin": 0.98
            },
            "feedback": {
                "rating": 4,
                "direction": "slight_right",
                "stability": 0.9,
                "notes": "整体不错，稍微偏右"
            },
            "reward": 4.0  # 计算得出的奖励值
        }
    ],
    "model_state": {
        "type": "gaussian_process",
        "params": {...},
        "train_samples": 5
    }
}
```

### 5.2 先验知识构建

```python
class PriorBuilder:
    """从现有d6a文件构建先验"""

    def build_from_directory(self, d6a_dir):
        """
        分析现有d6a文件，提取偏移模式

        例如:
        - go66.d6a: 右偏5度 → bias_correction = +5
        - go77.d6a: 左偏3度 → bias_correction = -3
        """
        priors = []

        for d6a_file in glob.glob(f"{d6a_dir}/*.d6a"):
            features = self.extract_features(d6a_file)
            # 人类需要标注这是什么偏移
            priors.append(features)

        return priors

    def extract_features(self, d6a_file):
        """提取d6a文件的特征"""
        data = self.load_d6a(d6a_file)

        features = {
            'left_hip_mean': np.mean(data[:, 'left_hip']),
            'right_hip_mean': np.mean(data[:, 'right_hip']),
            'hip_asymmetry': np.mean(data[:, 'left_hip']) - np.mean(data[:, 'right_hip']),
            'step_period': self.estimate_period(data),
            'servo_ranges': {k: np.ptp(data[k]) for k in data.keys()},
        }

        return features
```

---

## 6. 核心算法

### 6.1 Bayesian Optimization Loop

```python
def bayesian_optimization_loop(
    action_space: ActionSpace,
    model: SurrogateModel,
    acq_func: AcquisitionFunction,
    human_interface: HumanFeedbackInterface,
    max_iter: int = 20,
):
    """
    贝叶斯优化主循环
    """

    # 1. 初始化 - 添加一些随机探索点
    initial_samples = 3
    for _ in range(initial_samples):
        x_random = action_space.sample_random()
        reward = human_interface.get_feedback(x_random)
        model.add_observation(x_random, reward)

    # 2. 主循环
    best_reward = -np.inf
    best_action = None

    for iteration in range(max_iter):
        # a) 用模型预测所有候选点
        X_candidates = action_space.discretize()
        mean, std = model.predict_with_uncertainty(X_candidates)

        # b) 用采集函数计算得分
        scores = acq_func.evaluate(X_candidates, model, best_reward)

        # c) 选择得分最高的候选
        best_idx = np.argmax(scores)
        candidate = X_candidates[best_idx]

        # d) 生成d6a文件
        d6a_path = action_space.concept_to_d6a(candidate)

        # e) 获取人类反馈
        feedback = human_interface.get_feedback(d6a_path)
        reward = compute_reward(feedback)

        # f) 更新模型
        model.add_observation(candidate, reward)

        # g) 更新最优
        if reward > best_reward:
            best_reward = reward
            best_action = candidate

        # h) 打印状态
        print(f"Iter {iteration}: reward={reward:.2f}, best={best_reward:.2f}")

        # i) 检查收敛
        if model.get_uncertainty() < convergence_threshold:
            print("Converged! Stopping early.")
            break

    return best_action, best_reward
```

### 6.2 奖励函数设计

```python
def compute_reward(feedback: HumanFeedback) -> float:
    """
    从人类反馈计算数值奖励

    策略: 多目标加权
    """

    # 1. 评分转换 (1-5 → 0-1)
    rating_score = (feedback.rating - 1) / 4.0 if feedback.rating else 0.5

    # 2. 方向惩罚 (偏得越多，惩罚越大)
    direction_penalties = {
        'straight': 0.0,
        'slight_left': 0.1,
        'slight_right': 0.1,
        'left': 0.3,
        'right': 0.3,
        'heavy_left': 0.5,
        'heavy_right': 0.5,
        'fall': 1.0,  # 摔倒，最高惩罚
    }
    direction_penalty = direction_penalties.get(feedback.direction, 0.3)

    # 3. 稳定性分数
    stability_score = feedback.stability if feedback.stability else 0.5

    # 4. 综合奖励
    reward = (
        0.4 * rating_score +
        0.3 * (1 - direction_penalty) +  # 方向: 越直越高
        0.3 * stability_score
    )

    return reward  # 范围 [0, 1]


def compute_reward_comparative(feedback_A, feedback_B):
    """
    从比较反馈计算奖励 (Bradley-Terry模型)
    """
    # 如果A被选为更好的:
    # P(A > B) = 1 / (1 + exp(-(score_A - score_B)))
    # 用最大似然估计 score_A - score_B

    if feedback_A.preference == 'A':
        reward_A = 0.6
        reward_B = 0.4
    elif feedback_A.preference == 'B':
        reward_A = 0.4
        reward_B = 0.6
    else:  # same
        reward_A = 0.5
        reward_B = 0.5

    return reward_A, reward_B
```

---

## 7. 文件结构

```
tonypi-il/
├── pyproject.toml
├── README.md
├── LICENSE
│
├── tonypi_cli/
│   ├── __init__.py
│   ├── main.py                 # CLI入口
│   │
│   ├── cli/
│   │   ├── __init__.py
│   │   ├── commands.py          # CLI命令定义
│   │   └── ui.py                # 用户界面 (Rich)
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── action_space.py      # 动作空间定义
│   │   ├── encoder.py           # 动作编码器
│   │   ├── decoder.py           # 动作解码器
│   │   └── d6a_io.py            # d6a文件读写
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── surrogate.py         # 代理模型基类
│   │   ├── gp_model.py          # 高斯过程
│   │   ├── ensemble.py          # 集成模型
│   │   └── reward.py            # 奖励函数
│   │
│   ├── optimizer/
│   │   ├── __init__.py
│   │   ├── acquisition.py       # 采集函数
│   │   ├── optimizer.py         # 优化器
│   │   └── prior.py            # 先验构建
│   │
│   ├── feedback/
│   │   ├── __init__.py
│   │   ├── interface.py         # 反馈接口
│   │   └── types.py            # 反馈数据结构
│   │
│   └── storage/
│       ├── __init__.py
│       ├── database.py          # 数据库管理
│       └── config.py            # 配置管理
│
└── tests/
    ├── test_action_space.py
    ├── test_encoder.py
    ├── test_models.py
    └── test_integration.py
```

---

## 8. 技术栈

| 组件 | 技术选型 | 理由 |
|------|----------|------|
| CLI框架 | **Typer + Rich** | Pythonic、自动补全、终端美化 |
| 代理模型 | **scikit-learn GP** | 成熟、小样本友好 |
| 贝叶斯优化 | **scikit-optimize** | 现成的BO框架 |
| 数据存储 | **JSON** | 轻量、人类可读 |
| 配置管理 | **dataclass + yaml** | 结构化配置 |
| 测试 | **pytest** | Python标准 |

---

## 9. 开发计划

### Phase 1: 核心模块 (MVP)
- [ ] 项目脚手架 (pyproject.toml, 目录结构)
- [ ] d6a文件读写模块
- [ ] 动作编码器/解码器 (概念空间降维)
- [ ] 简单代理模型 (高斯过程)
- [ ] 基本CLI命令 (init, scan, eval, compare, optimize)
- [ ] 人类反馈接口 (评分/AB比较/方向细粒度)
- [ ] 先验知识构建器 (从现有d6a扫描)

### Phase 2: 优化增强
- [ ] 多种采集函数 (UCB, EI, Thompson)
- [ ] 集成模型 (应对小样本)
- [ ] 历史数据库管理
- [ ] 收敛检测
- [ ] 可自定义目标权重

### Phase 3: 用户体验
- [ ] Rich终端UI美化 (Banner: Gewis Lab / tjcu / For TonyPi)
- [ ] 进度条和状态显示
- [ ] 分析命令 (可视化学习曲线)
- [ ] 导出/导入功能
- [ ] 方向细粒度反馈命令 (feedback)
- [ ] 权重标记命令 (weight)

### Phase 4: 高级特性
- [ ] 多目标优化 (Pareto)
- [ ] 迁移学习 (跨环境)
- [ ] 主动学习策略
- [ ] 批量测试支持

---

## 10. API设计

### 10.1 核心类API

```python
# tonypi_cli/core/action_space.py
class ActionSpace:
    def __init__(self, base_action_path: str = None)
    def concept_to_d6a(self, concept_vector: np.ndarray) -> str
    def d6a_to_concept(self, d6a_path: str) -> np.ndarray
    def sample_random(self, n: int = 1) -> np.ndarray
    def discretize(self, resolution: int = 5) -> np.ndarray

# tonypi_cli/models/surrogate.py
class SurrogateModel(ABC):
    def fit(self, X: np.ndarray, y: np.ndarray)
    def predict(self, X: np.ndarray) -> np.ndarray
    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]
    def add_observation(self, x: np.ndarray, y: float)

# tonypi_cli/optimizer/optimizer.py
class BayesianOptimizer:
    def __init__(
        self,
        action_space: ActionSpace,
        model: SurrogateModel,
        acquisition: AcquisitionFunction,
        feedback_interface: HumanFeedbackInterface,
    )
    def step(self) -> str  # 返回生成的d6a路径
    def run(self, max_iter: int = 20)
    def get_best(self) -> Tuple[np.ndarray, float]
```

### 10.2 CLI API

```python
# tonypi_cli/main.py
import typer

app = typer.Typer(add_completion=False)

@app.command()
def init(
    base_action: str = typer.Option(None, help="基准动作d6a文件"),
    force: bool = typer.Option(False, help="强制重新初始化"),
):
    """初始化TonyPi优化项目"""
    pass

@app.command()
def eval(
    action: str = typer.Argument(..., help="动作组文件路径"),
    rating: int = typer.Option(None, help="1-5评分"),
):
    """评估动作组"""
    pass

@app.command()
def optimize(
    max_iter: int = typer.Option(20, help="最大迭代次数"),
    strategy: str = typer.Option("ei", help="优化策略: ei/ucb/thompson"),
    output: str = typer.Option("output.d6a", help="最终输出文件"),
):
    """启动优化循环"""
    pass

@app.command()
def analyze(
    show_history: bool = False,
    predict: bool = True,
):
    """分析当前优化状态"""
    pass
```

---

## 11. 错误处理

```python
# 定义的异常类
class TonyPiError(Exception):
    """基础异常"""
    pass

class D6aReadError(TonyPiError):
    """d6a文件读取错误"""
    pass

class ModelNotFittedError(TonyPiError):
    """模型未训练"""
    pass

class InvalidFeedbackError(TonyPiError):
    """无效的人类反馈"""
    pass

class ConvergenceError(TonyPiError):
    """未收敛"""
    pass
```

---

## 12. 扩展点

### 12.1 自定义代理模型
```python
# 用户可以实现自己的代理模型
class CustomSurrogateModel(SurrogateModel):
    def __init__(self):
        self.model = MyCustomModel()

    def predict_with_uncertainty(self, X):
        # 自定义预测逻辑
        pass
```

### 12.2 自定义采集函数
```python
# 用户可以实现自己的采集函数
class CustomAcquisition(AcquisitionFunction):
    def evaluate(self, X_candidates, model, best_reward):
        # 自定义采集逻辑
        pass
```

### 12.3 插件系统
```python
# plugins/
# ├── my_custom_model.py
# ├── my_custom_acquisition.py
# └── my_custom_reward.py

# 在config.yaml中注册
# plugins:
#   - my_custom_model
#   - my_custom_acquisition
```

---

## 13. 测试策略

### 13.1 单元测试
```python
# tests/test_encoder.py
def test_concept_to_d6a_roundtrip():
    space = ActionSpace("base.d6a")
    concept = np.array([2.0, 1.02, 1.05, 0.98])
    d6a_path = space.concept_to_d6a(concept)
    recovered = space.d6a_to_concept(d6a_path)
    assert np.allclose(concept, recovered, atol=0.1)
```

### 13.2 集成测试
```python
# tests/test_integration.py
def test_full_optimization_loop():
    # 用模拟人类反馈测试完整流程
    pass
```

### 13.3 模拟测试 (无需真机)
```python
# tests/test_simulation.py
def test_optimizer_finds_minimum():
    # 定义一个模拟的"真"函数
    # 验证优化器能找到最优解
    pass
```

---

## 14. 文档

### 14.1 用户文档结构
```
docs/
├── README.md              # 快速开始
├── installation.md        # 安装指南
├── quickstart.md          # 5分钟入门
├── tutorial.md           # 详细教程
├── cli_reference.md       # CLI命令参考
├── configuration.md       # 配置说明
├── api_reference.md       # API参考
├── troubleshooting.md     # 故障排除
└── faq.md                # 常见问题
```

### 14.2 开发者文档
```
docs/dev/
├── architecture.md       # 系统架构
├── contributing.md       # 贡献指南
└── plugins.md           # 插件开发
```

---

## 15. 许可和依赖

### 15.1 依赖
```toml
# pyproject.toml
[project]
dependencies = [
    "typer>=0.9.0",
    "rich>=13.0.0",
    "numpy>=1.24.0",
    "scikit-learn>=1.3.0",
    "scikit-optimize>=0.9.0",
    "pandas>=2.0.0",
    "pydantic>=2.0.0",
    "pytest>=7.0.0",
]
```

### 15.2 许可
MIT License

---

## 16. 附录

### A. 术语表

| 术语 | 定义 |
|------|------|
| Surrogate Model | 代理模型：用简单模型拟合复杂函数 |
| Acquisition Function | 采集函数：决定下一步探索哪里 |
| Thompson Sampling | Thompson采样：一种探索策略 |
| UCB | Upper Confidence Bound：置信上界 |
| Expected Improvement | 期望改进量 |
| Prior | 先验： Prior Knowledge |
| Posterior | 后验：结合数据后的知识 |
| Concept Space | 概念空间：降维后的参数空间 |

### B. 参考资料

1. Gaussian Processes for Machine Learning - Rasmussen & Williams
2. Bayesian Optimization - Snoek, Larochelle, Adams
3. Human-in-the-Loop Optimization - [相关论文]
4. TonyPi Robot Documentation - [机器人文档]

---

## 17. 需求确认 (已确认)

### 17.1 品牌
- **品牌**: Gewis Lab (小字: tjcu)
- **主打**: For TonyPi

### 17.2 反馈方式 (多模式融合)
```
1. 绝对评分: 1-5分 直接评价
2. AB比较: AI生成两个候选动作，人类测试后选择A/B/A≈B
3. 方向细粒度反馈: 偏左10/偏左9/.../偏左1/直行/偏右1/.../偏右9/偏右10
4. 权重标记: 用户可以指定某个d6a"权重更高/更低"
```

### 17.3 基准动作
- 不使用固定基准
- 扫描现有d6a文件，构建先验知识库
- 从 `ActionGroups/` 目录自动分析现有动作组的偏移特征
- 人类可标注某些d6a"表现好/差"，纳入先验权重

### 17.4 优化目标
- 可自定义权重: `stability`, `straightness`, `speed`
- 示例: `--weights stability=0.5,straightness=0.3,speed=0.2`
- 默认: stability > straightness > speed

### 17.5 界面
- 纯CLI (Typer + Rich)
- 无Web/GUI依赖

---

*文档版本: 1.0*
*最后更新: 2026-04-20*
