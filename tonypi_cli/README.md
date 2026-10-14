# TonyPi CLI — 交互式动作调优 (Bayesian Optimization + laya)

> **Gewis Lab / tjcu — For TonyPi (幻尔科技)**
>
> 用 5 维概念空间 + 高斯过程贝叶斯优化, 通过 5-20 次人类反馈收敛出适配**当前这台机器人**的行走动作。
> 人类反馈支持自然语言: **laya 决策模型本地解析** (中文, ~0.5s, 离线), 低置信走**云端 LLM 兜底** (可选)。
> 产物为**真机 SQLite d6a 格式**, 与官方 TonyPi 1.20 GUI / ActionGroups 完全兼容。

---

## 一键安装

```bash
# macOS / Linux
bash install.sh

# Windows (cmd)
install.bat
```

脚本自动完成: 安装 [uv](https://github.com/astral-sh/uv) → 创建 Python 3.12 虚拟环境 →
依赖全装 (见 [requirements.txt](../requirements.txt), 含 laya + PyTorch) →
检查 laya 模型权重 (git lfs) → 冒烟测试。

手动安装 (等价步骤):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e .
git lfs pull            # 拉取 laya 模型权重 (~1.4GB)
source .venv/bin/activate
tonypi version
```

---

## 快速开始 (完整闭环)

```bash
source .venv/bin/activate

# 1. 初始化, 指定基准动作 (官方标准动作组)
tonypi init --base tonypi_cli/ActionGroups/go.d6a --robot R01

# 2. 扫描官方动作组构建先验 (108 个标准动作)
tonypi scan tonypi_cli/ActionGroups --output .tonypi/priors/std.json

# 3. 查看舵机 ID 映射 (16 路 + 手爪)
tonypi servos

# 4. 自然语言反馈 —— 中文描述, laya 本地解析, 自动入库
tonypi chat "左腿拖地，走得偏左，转弯的时候很晃"
tonypi chat "这次比较直，就是有点慢" --file tonypi_cli/ActionGroups/go.d6a

# 5. 优化循环 (生成 A/B 候选, 支持 a/b/s 或自然语言反馈)
tonypi optimize --max-iter 10 --strategy thompson

# 6. 导出最优动作 (SQLite 真机格式)
tonypi export "[2.5, 1.05, 1.0, 0.98, 1.1]" --base tonypi_cli/ActionGroups/go.d6a -o best.d6a

# 7. 部署到树莓派
tonypi deploy best.d6a --host pi@192.168.1.100

# 或者全程用交互菜单 (含语言反馈/优化/导出)
tonypi shell
```

---

## 命令一览

| 命令 | 作用 |
|---|---|
| `init --base <d6a> [--robot ID]` | 初始化 `.tonypi/` 项目 (配置/数据库/目录) |
| `scan <dir> [--output f]` | 扫描 d6a 目录构建先验知识库 |
| `info <d6a>` | 查看帧数/格式/时间/髋不对称统计 |
| `chat [文本] [-f file]` | **自然语言反馈**: 中文→laya 本地解析→置信门控→入库 |
| `eval / compare / feedback / weight` | 传统评分 / AB 对比 / 方向细粒度 / 权重标记 |
| `optimize [--base] [--max-iter] [--strategy ei\|ucb\|thompson]` | 贝叶斯优化循环 (默认 thompson) |
| `analyze [--report]` | 数据统计; `--report` 用云端 LLM 生成中文调机报告 |
| `export <concept> --base <d6a> -o <out>` | 概念向量 → 真机 d6a |
| `deploy <d6a> --host pi@IP` | scp 部署到树莓派 ActionGroups |
| `servos` | 16 舵机 ID/中文名/自由度/概念空间作用表 |
| `shell` | 交互菜单 (0=语言反馈 … 9=舵机表, 完整闭环) |
| `version` | 版本与集成信息 |

---

## 5 维概念空间 (优化旋钮)

| 维 | 范围 | 作用 | 适用场景 |
|---|---|---|---|
| `bias_correction` | -10 ~ +10 | 左右髋屈伸反向偏置 (ID3/ID11) | 走路偏左/偏右 |
| `symmetry_factor` | 0.8 ~ 1.2 | 双腿摆幅对称缩放 | 左右步态不对称 |
| `step_amplitude` | 0.9 ~ 1.1 | 腿部摆动幅度整体缩放 | 步幅太小/太大 |
| `stability_margin` | 0.95 ~ 1.05 | 腿部动作向中位收缩 | 越大越保守越稳 |
| `time_scale` | 0.8 ~ 1.2 | 全部帧时间缩放 | **新旧舵机响应差异** |

设计原则: 只改腿 (ID 1-4 / 9-12) 和时间; 手臂/手爪保持动作库原样; 手爪 S17/18 不动。
每台机器人差异 = 偏差表校准 (静态) + 概念空间搜索 (动态) + `--robot` 数据隔离。

---

## 舵机 ID 映射 (三重验证: GUI 截图 + 108 动作组数值镜像 + convert.py)

```
右腿组: ID 1 右脚踝  ID 2 右膝  ID 3 右髋屈伸  ID 4 右髋侧摆
左腿组: ID 9 左脚踝  ID10 左膝  ID11 左髋屈伸  ID12 左髋侧摆
右臂组: ID 5 右腕    ID 6 右肘  ID 7 右上臂    ID 8 右肩
左臂组: ID13 左腕    ID14 左肘  ID15 左上臂    ID16 左肩
手爪:   ID17 右爪    ID18 左爪  (GUI "开合手掌")

镜像对 (成对操作): 1<->9  2<->10  3<->11  4<->12  5<->13  6<->14  7<->15  8<->16
d6a 文件: ServoN 列 = ID N; 值域 0-1000 (中位 500); Time = 帧间隔 ms
验证: 官方 GUI 拖动 ID:1 滑块, 看哪只脚动 (左右以实测为准)
```

完整表: `tonypi servos`

---

## laya 集成 (本地决策模型)

- **模型**: [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) (Apache 2.0)
  - `laya_models/laya` — 421M ModernBERT-large 决策头 (英文/大模型)
  - `laya_models/laya-multilingual` — 322M mmBERT (中文/100+语言, 自动路由)
  - 上游 README 备份: [`laya_models/laya/README.md`](../laya_models/laya/README.md)
- **权重入库**: `*.safetensors` 走 **git lfs** (`.gitattributes`), 离线可用, 无需现场联网
- **加载顺序**: 本地 `laya_models/` → HuggingFace Hub 回退
- **分层提问**: 21 级方向反馈拆成 `direction(3) x severity(3)` —— laya 在 >20 选项时掉点 (官方已知限制)
- **概率门控**: `answer_confidence < 0.70` → 交互模式追问人工确认, 非交互标注 `[低置信自动采纳]`
- **零样本即用**: 不需要微调; 比较句 (A/B) 用中文规则优先, laya 兜底 (laya 对中文比较句零样本不稳, 已实测)

```python
# 反馈解析链 (tonypi chat / shell[0] / optimize 语言输入共用)
文本 → [中文比较句规则? → pick]
     → laya 本地 (single: part/direction/severity/stability/fell_down)
     → 置信门控: 高→自动入库 | 低→交互确认 / [非交互标注]
     → laya 失败/更低置信 → 云端 LLM (若配置 .env) → 手动兜底
     → HumanFeedback + RewardComputer → 数据库
```

## 云端 LLM (可选, laya 优先)

```bash
cp .env.example .env       # 填入 TONYPI_LLM_API_KEY (任何 OpenAI 兼容网关)
tonypi analyze --report    # 生成中文调机报告
```

不配置则纯本地模式, 完全离线可用。用途: laya 低置信兜底、复杂长文本解析、调机报告。

---

## d6a 真机格式 (已闭环验证)

```
SQLite 3, 单表 ActionGroup:
  [Index] INTEGER PRIMARY KEY AUTOINCREMENT,
  Time INT,               -- 帧间隔 ms
  Servo1 INT ... Servo18 INT  -- 0-1000
与官方 ActionGroups/convert.py schema 文本一致; round-trip 测试覆盖。
产物可直接 scp 到树莓派 /home/pi/TonyPi/ActionGroups, 或用官方 GUI 打开。
```

验证命令:

```bash
tonypi info tonypi_cli/ActionGroups/go.d6a   # 格式: sqlite
python -c "from tonypi_cli.core.d6a_io import d6a_roundtrip_ok; print(d6a_roundtrip_ok('tonypi_cli/ActionGroups/go.d6a'))"
```

---

## 目录结构

```
Robot-competition/
├── pyproject.toml            # 打包 (入口 tonypi = tonypi_cli.main:main)
├── requirements.txt          # 一键 pip 依赖锁定
├── install.sh / install.bat  # 一键安装
├── .env.example              # 云端 LLM 配置模板
├── .gitattributes            # git lfs: laya_models/**/*.safetensors
├── laya_models/              # laya 权重 (git lfs, ~1.4GB)
│   ├── laya/                 #   英文大模型 + 上游 README
│   └── laya-multilingual/    #   中文/多语言
├── tonypi_cli/
│   ├── main.py               # CLI 入口
│   ├── ActionGroups/         # 108 个官方标准动作组 (SQLite d6a)
│   ├── cli/commands.py       # 全部命令 + shell
│   ├── core/servo_map.py     # 舵机定义 (ID/中文/镜像/概念空间作用)
│   ├── core/d6a_io.py        # SQLite 读写 (真机兼容)
│   ├── core/encoder.py       # 5 维概念空间 <-> d6a
│   ├── feedback/laya_parser.py   # laya 本地解析 + 概率门控
│   ├── feedback/cloud_llm.py     # 云端 OpenAI 兼容客户端
│   ├── feedback/interface.py     # 反馈接口 (语言 AB 解析)
│   ├── models/               # GP / 集成模型 / 采集函数 (EI/UCB/Thompson)
│   ├── optimizer/            # BO 主循环 / 先验
│   └── storage/              # 配置 + JSON 数据库
└── .tonypi/                  # 运行产物 (已 gitignore): 配置/数据库/候选/最优
```

---

## 测试

```bash
.venv/bin/python -m pytest tonypi_cli/tests/ -q    # 17 passed
```

覆盖: SQLite round-trip / 官方 schema 一致 / 值域裁剪 / 官方动作组可读 / 反馈类型 / GP 模型。

---

## 多台机器人个体差异 (推荐流程)

1. **静态校准**: 官方 GUI `舵机回中` + `读取/下载偏差` (每台各自的偏差表)
2. **数据隔离**: `tonypi init --robot R01` (每台独立 `.tonypi/`)
3. **共享先验**: 同一份 ActionGroups 扫描结果共享
4. **动态搜索**: `time_scale` 吸收新旧舵机响应差, `bias/symmetry` 吸收装配差
5. **迁移**: 一台调好后, 用其最优概念作另一台的起点 (`export` 后微调)

## 上游与许可

- laya: Apache 2.0, https://github.com/NandhaKishorM/laya
- 本 CLI: MIT
