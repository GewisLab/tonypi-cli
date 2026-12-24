# TonyPi CLI — Interactive Motion Tuning (Bayesian Optimization + laya)

> 中文文档见 [README.md](README.md)（AtomGit 主仓库默认中文）。

> **Gewis Lab / TJCU — for TonyPi (Hiwonder / 幻尔科技)**

Converge a walking motion tailored to **your specific robot** from 5–20 rounds of human feedback, using a 5-D concept space and Gaussian-process Bayesian optimization. Feedback can be natural language: the **laya decision model parses Chinese locally** (~0.5 s, offline-capable), with optional cloud LLM fallback for low-confidence cases. Output is the **on-robot SQLite d6a format**, fully compatible with the official TonyPi 1.20 GUI / ActionGroups.

## One-click install

```bash
# macOS / Linux
bash install.sh

# Windows (cmd)
install.bat
```

The script installs [uv](https://github.com/astral-sh/uv), creates a Python 3.12 virtual environment, installs all dependencies (including laya + PyTorch), checks laya model weights and runs a smoke test.

Manual equivalent:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
tonypi version
```

## laya model weights (not distributed in this repo)

laya weights (~1.5 GB) are **not committed**; obtain them in one of two ways:

```bash
# Option 1: pre-download with huggingface-cli (recommended offline; place under laya_models/)
pip install -U "huggingface_hub[cli]"
huggingface-cli download convaiinnovations/laya --local-dir laya_models/laya
huggingface-cli download convaiinnovations/laya-multilingual --local-dir laya_models/laya-multilingual

# Option 2: do nothing — laya downloads automatically from HuggingFace Hub on first use (needs internet)
```

- Routing: Chinese feedback → `laya-multilingual` (322M mmBERT, 100+ languages); English → `laya` (421M ModernBERT-large)
- Works without weights: numeric feedback, `optimize` and `export` do not depend on laya; language feedback degrades through `laya → cloud LLM (.env) → manual`
- Fully offline: pre-download weights and leave `.env` unset

## Quick start (full loop)

```bash
source .venv/bin/activate

# 1. Initialize with a base motion (official action group)
tonypi init --base tonypi_cli/ActionGroups/go.d6a --robot R01

# 2. Scan official action groups to build priors (108 standard motions)
tonypi scan tonypi_cli/ActionGroups --output .tonypi/priors/std.json

# 3. Show servo ID mapping (16 channels + gripper)
tonypi servos

# 4. Natural-language feedback (parsed locally by laya)
tonypi chat "左腿拖地，走得偏左，转弯的时候很晃"
tonypi chat "这次比较直，就是有点慢" --file tonypi_cli/ActionGroups/go.d6a

# 5. Optimization loop (A/B candidates, a/b/s or natural-language feedback)
tonypi optimize --max-iter 10 --strategy thompson

# 6. Export best motion (SQLite on-robot format)
tonypi export "[2.5, 1.05, 1.0, 0.98, 1.1]" --base tonypi_cli/ActionGroups/go.d6a -o best.d6a

# 7. Deploy to Raspberry Pi
tonypi deploy best.d6a --host pi@192.168.1.100

# Or use the interactive menu (language feedback / optimize / export)
tonypi shell
```

## Commands

| Command | Purpose |
|---|---|
| `init --base <d6a> [--robot ID]` | Initialize `.tonypi/` project (config/db/dirs) |
| `scan <dir> [--output f]` | Scan d6a directory to build prior knowledge base |
| `info <d6a>` | Show frames/format/time/hip-asymmetry stats |
| `chat [text] [-f file]` | **Natural-language feedback**: Chinese → local laya → confidence gate → store |
| `eval / compare / feedback / weight` | Traditional scoring / A-B compare / direction feedback / weight tagging |
| `optimize [--base] [--max-iter] [--strategy ei\|ucb\|thompson]` | Bayesian optimization loop (default thompson) |
| `analyze [--report]` | Data statistics; `--report` uses cloud LLM to generate a Chinese tuning report |
| `export <concept> --base <d6a> -o <out>` | Concept vector → on-robot d6a |
| `deploy <d6a> --host pi@IP` | scp deploy to Raspberry Pi ActionGroups |
| `servos` | Table of 16 servo IDs / names / DOF / concept-space effect |
| `shell` | Interactive menu (full loop) |
| `version` | Version and integration info |

## 5-D concept space (optimization knobs)

| Dimension | Range | Effect | Use case |
|---|---|---|---|
| `bias_correction` | -10 ~ +10 | Left/right hip flexion-extension bias (ID3/ID11) | Walks left/right |
| `symmetry_factor` | 0.8 ~ 1.2 | Symmetric leg swing scaling | Asymmetric gait |
| `step_amplitude` | 0.9 ~ 1.1 | Overall leg swing amplitude | Step too small/large |
| `stability_margin` | 0.95 ~ 1.05 | Shrink leg motion toward neutral | Larger = more conservative/stable |
| `time_scale` | 0.8 ~ 1.2 | Time scaling of all frames | **Old vs new servo response differences** |

Design: only legs (ID 1-4 / 9-12) and time are modified; arms/gripper keep the original action library; gripper S17/18 untouched. Per-robot differences = calibration table (static) + concept-space search (dynamic) + `--robot` data isolation.
