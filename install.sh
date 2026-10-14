#!/usr/bin/env bash
# ============================================================
# TonyPi CLI 一键安装部署 (macOS / Linux)
#   自动: uv + Python3.12 虚拟环境 + 全部依赖 + laya 模型检查
# 用法: bash install.sh
# ============================================================
set -e
cd "$(dirname "$0")"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
ok()   { echo -e "${GREEN}[OK]${NC} $1"; }
warn() { echo -e "${YELLOW}[!!]${NC} $1"; }
die()  { echo -e "${RED}[FAIL]${NC} $1"; exit 1; }

echo "=============================================="
echo " TonyPi CLI + laya 一键安装"
echo "=============================================="

# ---------- 1. uv (Python 版本管理 + 虚拟环境) ----------
if ! command -v uv >/dev/null 2>&1; then
    warn "未检测到 uv, 正在安装 (官方安装脚本)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || die "uv 安装失败, 请手动: pip install uv"
ok "uv $(uv --version | awk '{print $2}')"

# ---------- 2. Python 3.10+ 虚拟环境 ----------
if [ ! -d .venv ]; then
    echo "-> 创建虚拟环境 (自动下载 Python 3.12)..."
    uv venv --python 3.12 .venv || die "创建虚拟环境失败"
fi
ok "虚拟环境 .venv"

# ---------- 3. 依赖安装 ----------
echo "-> 安装依赖 (含 laya + PyTorch, 首次约需几分钟)..."
uv pip install --python .venv/bin/python -r requirements.txt \
    || die "依赖安装失败 (可重试: uv pip install --python .venv/bin/python -r requirements.txt)"
uv pip install --python .venv/bin/python -e . || die "本体安装失败"
ok "依赖 + tonypi_cli 已安装"

# ---------- 4. laya 模型权重检查 (从 HuggingFace Hub 获取) ----------
MODEL_MAIN="laya_models/laya/model.safetensors"
MODEL_MULTI="laya_models/laya-multilingual/model.safetensors"
if [ -f "$MODEL_MAIN" ] && [ -f "$MODEL_MULTI" ]; then
    ok "laya 模型权重就位 (本地, 离线可用)"
else
    warn "laya 模型权重缺失 (约 1.5GB, 不随仓库分发)"
    echo "-> 预下载 (离线环境推荐):"
    echo "   pip install -U 'huggingface_hub[cli]'"
    echo "   huggingface-cli download convaiinnovations/laya --local-dir laya_models/laya"
    echo "   huggingface-cli download convaiinnovations/laya-multilingual --local-dir laya_models/laya-multilingual"
    warn "不下载也可用: 语言反馈首次使用时 laya 自动从 HF 下载 (需联网); 数值反馈不受影响"
fi

# ---------- 5. 冒烟测试 ----------
echo "-> 冒烟测试..."
if .venv/bin/tonypi version >/dev/null 2>&1 || .venv/bin/python -m tonypi_cli.main version >/dev/null 2>&1; then
    ok "CLI 可运行"
else
    warn "CLI 入口测试失败, 可用 .venv/bin/python -m tonypi_cli.main 调试"
fi

cat << 'EOF'

==============================================
 安装完成! 快速开始
==============================================
  source .venv/bin/activate          # 激活环境
  tonypi version                     # 版本
  tonypi servos                      # 舵机 ID 映射表
  tonypi init --base tonypi_cli/ActionGroups/go.d6a
  tonypi scan tonypi_cli/ActionGroups --output .tonypi/priors/std.json
  tonypi chat                        # 中文自然语言反馈 (laya 本地解析)
  tonypi shell                       # 交互式菜单 (完整闭环)
  tonypi analyze --report            # 云端调机报告 (可选, 需 .env 配 key)

 云端 LLM (可选): cp .env.example .env 后填入 TONYPI_LLM_API_KEY
 离线环境: 预下载 laya 权重到 laya_models/ (见上方提示) 后全部本地运行
==============================================
EOF
