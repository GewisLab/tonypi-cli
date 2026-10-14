@echo off
REM ============================================================
REM  TonyPi CLI 一键安装部署 (Windows)
REM    自动: uv + Python3.12 虚拟环境 + 全部依赖 + laya 模型检查
REM 用法: 双击或 cmd 中执行 install.bat
REM ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==============================================
echo  TonyPi CLI + laya 一键安装 (Windows)
echo ==============================================

REM ---------- 1. uv ----------
where uv >nul 2>nul
if errorlevel 1 (
    echo [!!] 未检测到 uv, 正在安装...
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
where uv >nul 2>nul
if errorlevel 1 (
    echo [FAIL] uv 安装失败, 请手动: pip install uv
    exit /b 1
)
echo [OK] uv 已就绪

REM ---------- 2. 虚拟环境 ----------
if not exist .venv (
    echo -^> 创建虚拟环境 (自动下载 Python 3.12)...
    uv venv --python 3.12 .venv
    if errorlevel 1 (
        echo [FAIL] 创建虚拟环境失败
        exit /b 1
    )
)
echo [OK] 虚拟环境 .venv

REM ---------- 3. 依赖 ----------
echo -^> 安装依赖 (含 laya + PyTorch, 首次约需几分钟)...
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if errorlevel 1 (
    echo [FAIL] 依赖安装失败, 可重试:
    echo        uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    exit /b 1
)
uv pip install --python .venv\Scripts\python.exe -e .
if errorlevel 1 (
    echo [FAIL] 本体安装失败
    exit /b 1
)
echo [OK] 依赖 + tonypi_cli 已安装

REM ---------- 4. laya 模型检查 (从 HuggingFace Hub 获取) ----------
if exist "laya_models\laya\model.safetensors" if exist "laya_models\laya-multilingual\model.safetensors" (
    echo [OK] laya 模型权重就位 (本地, 离线可用)
) else (
    echo [!!] laya 模型权重缺失 (约 1.5GB, 不随仓库分发)
    echo       预下载 (离线环境推荐):
    echo       pip install -U "huggingface_hub[cli]"
    echo       huggingface-cli download convaiinnovations/laya --local-dir laya_models\laya
    echo       huggingface-cli download convaiinnovations/laya-multilingual --local-dir laya_models\laya-multilingual
    echo       不下载也可用: 语言反馈首次使用时 laya 自动从 HF 下载 (需联网); 数值反馈不受影响
)

REM ---------- 5. 冒烟测试 ----------
echo -^> 冒烟测试...
.venv\Scripts\tonypi.exe version >nul 2>nul
if errorlevel 1 (
    .venv\Scripts\python.exe -m tonypi_cli.main version >nul 2>nul
)
if errorlevel 1 (
    echo [!!] CLI 入口测试失败, 可用 .venv\Scripts\python.exe -m tonypi_cli.main 调试
) else (
    echo [OK] CLI 可运行
)

echo.
echo ==============================================
echo  安装完成! 快速开始 (先执行: .venv\Scripts\activate)
echo ==============================================
echo   tonypi servos                      舵机 ID 映射表
echo   tonypi init --base tonypi_cli\ActionGroups\go.d6a
echo   tonypi chat                        中文自然语言反馈
echo   tonypi shell                       交互式菜单 (完整闭环)
echo   tonypi analyze --report            云端调机报告 (可选)
echo.
echo   云端 LLM (可选): 复制 .env.example 为 .env 填入 API KEY
echo ==============================================
endlocal
