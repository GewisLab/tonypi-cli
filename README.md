# TonyPi Interactive Learning CLI

**品牌**: Gewis Lab - TJCU
**主打**: For TonyPi

## 项目状态

⚠️ **半成品警告**: 本项目正在开发中，核心算法已实现，但部分功能可能不稳定。

## 核心思想

### 问题背景

TonyPi 双足机器人需要在硬地板上直立行走。当前面临以下挑战：

1. **小样本困境**: 每次调整后需要人类测试反馈，只有 5-10 次反馈就要收敛
2. **无仿真环境**: 无法批量自动化测试，只能真机测试，成本高
3. **高维动作空间**: 18 个舵机 × N 帧，搜索空间巨大
4. **LLM 推理误差**: 让 LLM 写代码生成动作组容易出错

### 解决方案：贝叶斯优化 + 人类在环

```
传统流程:
人类反馈 → LLM 推理 → 写代码 → 生成 d6a → 测试 → 循环
     ↑                    ↓
     └────────────────────┘
          (LLM 可能出错)

优化后流程:
人类反馈 → 贝叶斯优化 → 直接生成 d6a → 测试 → 循环
     ↑
     └─ GP 代理模型 (小样本友好)
```

### 核心算法

#### 1. 概念空间降维

18 个舵机参数 → 4 个关键概念：

| 概念 | 说明 | 范围 |
|------|------|------|
| `bias_direction` | 左右偏移方向 | -1.0 ~ +1.0 |
| `symmetry_score` | 步态对称性 | 0.0 ~ 1.0 |
| `step_amplitude` | 步幅大小 | 0.0 ~ 1.0 |
| `stability_score` | 稳定性评分 | 0.0 ~ 1.0 |

**关键洞察**: 机器人的偏左/偏右主要由左右髋关节不对称性决定。

#### 2. 高斯过程代理模型

使用 **Gaussian Process (GP)** 作为代理模型：

```python
# 代理模型：学习 概念向量 → 奖励 的映射
class GaussianProcessModel:
    def predict(self, concept_vector):
        # 返回: (mean, std)
        # mean: 预测的奖励
        # std: 预测的不确定性
        return reward_mean, reward_std

    def update(self, concept_vector, actual_reward):
        # 根据人类反馈更新模型
        pass
```

**为什么用 GP？**
- **小样本友好**: 不需要大量数据
- **不确定性建模**: 显式量化模型对每个预测的置信度
- **概率预测**: 输出完整分布而非点估计

#### 3. 采集函数 (Acquisition Function)

决定下一步探索哪里：

```python
class UCB:  # Upper Confidence Bound
    def compute(self, mean, std, beta=2.0):
        return mean + beta * std  # 平衡探索/利用

class ExpectedImprovement:
    def compute(self, mean, std, best_reward):
        # 优先选择能超过当前最佳的动作
        pass

class ThompsonSampling:
    def sample(self, gp_model):
        # 从模型分布中采样
        return sampled_concept
```

#### 4. 优化循环

```
┌──────────────────────────────────────────────────────────────┐
│                     Bayesian Optimization Loop               │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  1. [初始化]                                                  │
│     - 加载基准 d6a 文件                                        │
│     - 扫描现有 d6a 构建先验知识                                 │
│     - 初始化 GP 模型                                          │
│                                                              │
│  2. [生成候选]                                                │
│     ┌─────────────────────────────────────────────────────┐   │
│     │ For each candidate:                                 │   │
│     │   score = acquisition(mean, std)                    │   │
│     │ Select top-2 candidates                            │   │
│     └─────────────────────────────────────────────────────┘   │
│                                                              │
│  3. [人类反馈]                                                │
│     - 测试候选 A 和候选 B                                       │
│     - 人类选择: A 好 / B 好 / 差不多                           │
│     - 转换为奖励信号                                          │
│                                                              │
│  4. [模型更新]                                                │
│     ┌─────────────────────────────────────────────────────┐   │
│     │ GP.update(candidate, reward)                        │   │
│     │  ↓                                                 │   │
│     │ 重新计算后验分布                                      │   │
│     └─────────────────────────────────────────────────────┘   │
│                                                              │
│  5. [收敛检测]                                                │
│     - 不确定性 < 阈值 → 收敛                                   │
│     - 达到最大迭代 → 停止                                     │
│     - 连续改进 < 阈值 → 停止                                   │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

### 人类反馈接口

支持多种反馈方式：

| 方式 | 说明 | 适用场景 |
|------|------|----------|
| **绝对评分** | 1-5 分直接评价 | 快速评估 |
| **AB 比较** | A vs B 选择 | 更精准的偏好学习 |
| **方向细粒度** | 偏左10 ~ 偏右10 | 详细的偏移描述 |
| **权重标记** | 标记重要/不重要 | 影响先验分布 |

### 先验知识构建

从现有 d6a 文件自动学习偏移模式：

```python
class PriorBuilder:
    def scan_directory(self, path):
        # 1. 扫描所有 d6a 文件
        # 2. 计算每个文件的 bias_estimate
        # 3. 统计偏移分布
        # 4. 构建先验分布

    def get_prior_statistics(self):
        return {
            'count': 31,          # 样本数量
            'bias_mean': 0.015,   # 平均偏移
            'bias_std': 0.156,    # 偏移标准差
        }
```

### 与传统 RL 的区别

| 方面 | 传统强化学习 | 本项目 (BOIL) |
|------|-------------|---------------|
| 奖励信号 | 自动环境交互 | 人类主观反馈 |
| 样本需求 | 数千~数百万 | 5-20 次 |
| 奖励函数 | 固定 | 动态人类偏好 |
| 探索策略 | epsilon-greedy 等 | 不确定性驱动 |
| 仿真环境 | 通常需要 | 不需要 |

## 项目结构

```
tonypi_cli/
├── pyproject.toml           # 项目配置
├── main.py                  # CLI 入口
├── core/
│   ├── d6a_io.py           # d6a 文件读写
│   └── encoder.py          # 动作编码器/解码器
├── models/
│   ├── surrogate.py        # 高斯过程代理模型
│   └── acquisition.py      # 采集函数
├── optimizer/
│   ├── optimizer.py        # 贝叶斯优化器
│   └── prior.py           # 先验知识构建
├── feedback/
│   ├── interface.py        # 人类反馈接口
│   └── types.py           # 反馈数据结构
├── storage/
│   ├── database.py         # 实验数据库
│   └── config.py           # 配置管理
└── cli/
    └── commands.py          # CLI 命令
```

## 使用方法

### 交互式 Shell (推荐)

```bash
python -m tonypi_cli.main shell
```

```
╭─────────────────────────────────────╮
│         TonyPi 交互式菜单          │
╰─────────────────────────────────────╯
[1] 评估动作组
[2] 对比动作组
[3] 提供方向反馈
[4] 标记权重
[5] 启动优化循环
[6] 查看当前状态
[7] 扫描d6a目录构建先验
[8] 导出最佳动作组
[q] 退出
```

### 典型工作流程

```
1. shell → 7 (扫描d6a目录，构建先验知识)
   └─ 排除不相关的动作文件

2. shell → 5 (启动优化循环)
   ├─ 输入基准d6a文件
   ├─ 设置最大迭代次数
   └─ 选择优化策略 (ei/ucb/thompson)

3. 优化过程中:
   ├─ 生成候选 A 和 B
   ├─ 测试两个动作
   └─ 反馈: A好/B好/差不多

4. shell → 6 (查看当前状态)
   └─ 查看已评估数量、最佳奖励等

5. shell → 8 (导出最佳动作组)
   └─ 导出为 d6a 文件
```

## 待实现功能

- [ ] 保存/加载优化会话
- [ ] 多目标优化 (Pareto)
- [ ] 跨环境迁移学习
- [ ] 主动学习策略优化
- [ ] 批量测试支持
- [ ] Web 可视化界面

## 依赖

- Python 3.8+
- typer (CLI框架)
- rich (终端UI)
- numpy
- scikit-learn
- scikit-optimize

## 安装

```bash
pip install -e .
```

## License

MIT

## 联系方式

**品牌**: Gewis Lab (TJCU)
**主打**: For TonyPi
