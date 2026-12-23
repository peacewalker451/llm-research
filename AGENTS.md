# AGENTS.md — `llm_research` 项目与科研协作上下文

> 本文件面向在本仓库工作的 AI Agent（T3 Code / Codex / Gemini / Claude Code 等），用于快速对齐科研目标、双端算力分工、目录结构、工程红线与常用命令。

---

## 1. 科研背景与主线目标

* **导师与课题组**：早稻田大学情報生産システム研究科（GIPS / IPS）古月敬之（Takayuki Furuzuki / Jinglu Hu）教授课题组。传统脉络为准线性核（Quasi-Linear Kernel / ARX / SVM），近年拓展至多适配器微调（MMtuning, KSEM 2025）与多语言指令跟随评测（**MaXIFE, ACL 2025**）。
* **修士核心课题（冲刺 CCF-A / ACL Full Paper）**：  
  **《Constraint-Aware Budgeted Multilingual Instruction Tuning via Quasi-Linear Kernel Coreset Selection（QL-Select）》**  
  在统一多语言开源基座（先 `Qwen/Qwen2.5-3B-Instruct`，后复验 `7B` 或第二模型）与**严格对齐的训练 token / 显存 / 时间预算**下，利用准线性核（全局线性不确定性 + 局部 RBF 分歧 + 动态贪心覆盖增益 + 语言/约束配额）筛选指令微调子集，提升低资源语言与困难格式约束在 MaXIFE 上的表现，并输出质量—成本 Pareto 前沿。
* **上下游衔接**：
  * `OPPO-Mente-Lab/MaXIFE` 负责“出卷与诊断”（23 单语 + 22 跨语言，每语 795 题、11 大类 / 47 细分约束，其中 32 类为纯规则评估、15 类为模型评估）。
  * 本仓库 `maxife_lab/` 负责“预算化数据选择 + LoRA 微调 + 自动化评测与统计汇报”，直接解决 MaXIFE 暴露出的低资源与困难约束短板。
* **详细调研背景**：见 `research_report.md` 与 `README.md`。

---

## 2. 多端环境与算力分工

| 环境 | 路径 / 硬件 | 核心职责 |
|---|---|---|
| **本地 Windows 主机（`LAPTOP-PU5BTRQH`）** | `D:\workspace\llm-research`；Ryzen 9 7945HX、32GB RAM、**RTX 4080 Laptop 12GB**、Miniconda Python 3.13、`uv`、PowerShell 7；VS Code 已装 `Google.colab`、`Jupyter`、`Remote-SSH`、`Ruff`、`LaTeX Workshop`、`Markdown All in One`、`GitLens` | 代码编写与审查、快速单元测试、小模型本地调试、通过 VS Code `Google.colab` 或浏览器直连 Colab Pro+、论文与汇报撰写 |
| **Google Colab Pro+** | L4 (24GB) / A100 (40/80GB)；持久化目录 `/content/drive/MyDrive/llm_research_maxife` | 真实 LLM 推理生成、一次性冻结特征提取、预算对齐 LoRA/QLoRA 训练、MaXIFE 规则与本地 7B Judge 评测 |
| **远程 Linux 服务器（`ddh`）** | `/root/dev/llm_research`（无 GPU，Python 3.10） | 文档整理、纯标准库全量测试（含真实 `third_party/MaXIFE`）与 GitHub 同步 |

* **远端 GitHub 仓库**：`https://github.com/peacewalker451/llm-research`（`main` 分支）
* **一键 Colab 入口**：`https://colab.research.google.com/github/peacewalker451/llm-research/blob/main/notebooks/Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb`

---

## 3. 仓库结构与核心模块速查

```text
llm-research/
├── AGENTS.md                         # 本文件（Agent 项目入口说明）
├── README.md                         # 项目总览（含早期 CPU 原型与 maxife_lab 入口）
├── COLAB_GUIDE.md                    # Google Colab Pro+ 实战手册（省 CU 策略与排障）
├── research_report.md                # 教授课题组调研、8 个备选方向与 CCF-A 投稿设计
├── requirements_colab.txt            # Colab Pro+ 依赖清单（不锁定 torch）
├── notebooks/
│   └── Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb  # Stage 1→6 完整可断点续跑 Notebook
├── maxife_lab/                       # 真实大模型科研代码包（顶层均纯 Python 标准库可导入）
│   ├── config.py                     # 23 单语/22 跨语言映射、Aya 19 可见/4 未见划分、GPU 档位、进度条
│   ├── maxife_bridge.py              # 无侵入桥接官方 MaXIFE（rule_only / local_judge / openai_api）
│   ├── generate.py                   # 断点续跑推理（HF SDPA+长度排序+OOM降批 / vLLM 128分块）
│   ├── data_pool.py                  # Aya + Tulu-3 防泄漏候选池、约束标注、TRL-free Assistant-Only Masking
│   ├── features.py                   # 冻结基座一次性提取末层/中间层表征、NLL、Token 熵与准备耗时
│   ├── selectors.py                  # 严格 token 预算对齐：7 种选样方法 + QL-Select 4 项消融
│   ├── train_lora.py                 # 原生 transformers.Trainer + PEFT LoRA/QLoRA 训练器（断点续训）
│   └── analysis.py                   # Paired Bootstrap 显著性、Pareto 前沿、ACL LaTeX 表、教授汇报
├── tests/                            # 纯 stdlib unittest（本地无 GPU/PyTorch 也可运行）
│   ├── test_maxife_bridge.py
│   ├── test_selectors_and_pool.py
│   ├── test_analysis_and_notebook.py
│   └── test_end_to_end_pipeline.py
├── quasilinear_router.py             # [早期 CPU 原型] 路由器合成实验
├── kernel_selection.py               # [早期 CPU 原型] 准线性核数据选择合成实验
├── real_toy_router.py                # [早期 CPU 原型] tiny-random-mbart 管线验证
└── third_party/MaXIFE/               # [.gitignore 忽略] 官方 OPPO-Mente-Lab/MaXIFE（按需克隆，严禁改动）
```

---

## 4. 科研红线与工程约定（Agent 必须遵守）

1. **零数据泄漏红线**：
   * 严禁将 MaXIFE 任何测试题混入 SFT 训练数据。
   * `CohereLabs/aya_dataset` 天然覆盖 MaXIFE 23 语中的 **19 种可见语言**；其余 **4 种语言（`armenian/hy`、`georgian/ka`、`quechua/qu`、`romanian/ro`）必须保持严格零样本未见**，作为跨语言迁移测试集。
2. **公平对照红线**：
   * 对比 `full` / `random` / `random_quota` / `length_top` / `kcenter` / `lang_separability` / `ql_select` 时，必须保证**训练 token 预算一致**（`actual_selected_tokens <= budget_tokens`）、LoRA 参数、解码参数（`temperature=0.0`）和随机种子严格对齐。
   * `rule_only` 阶段与 `local_judge` 阶段评测结果严禁混在一起取平均（`analysis.py` 通过 `--judge-mode` 隔离）。
3. **诚实汇报红线**：
   * 早期 CPU 原型（`quasilinear_router.py`、`kernel_selection.py`、`real_toy_router.py`）仅作可行性预研，**严禁当作真实 LLM 论文结论**。
   * 若真实实验在 3+ 随机种子和严格 token 对齐下未见显著增益，应如实收缩主张为实证分析，不虚报提升。
4. **工程与安全红线**：
   * **禁止修改 `third_party/MaXIFE/`** 内任何文件（官方仓库通过 `maxife_bridge.py` 动态加载）。
   * **`maxife_lab/` 顶层导入必须保持纯 Python 标准库兼容**，`torch` / `transformers` / `peft` / `vllm` / `bitsandbytes` 等重依赖必须懒加载在函数内部，确保无 GPU 环境也能运行 CLI `--help` 与回归测试。
   * **禁止在代码、日志、Notebook 或提交中硬编码任何 API Key / HF Token / GitHub Token**；忽略 `.env`、`api_config*.txt`、`agent_conversation_log.md`。
   * 未经用户明确要求，**不手动修改现有 Conda / venv 环境目录**。

---

## 5. 常用开发与验证命令

### 本地拉取官方 MaXIFE（首次运行全量测试时需要）
```bash
git clone --depth 1 https://github.com/OPPO-Mente-Lab/MaXIFE.git third_party/MaXIFE
```

### 运行语法检查与全部单元/集成测试（无需 GPU / PyTorch）
```bash
python -m py_compile maxife_lab/*.py tests/*.py
python -m unittest discover -s tests -v
```
*(若尚未克隆 `third_party/MaXIFE`，依赖官方 MaXIFE 数据的测试会自动 skip，其余纯逻辑与 Notebook 校验测试仍全部执行。)*

### Colab Pro+ 典型单阶段命令参考
```bash
# Stage 1：基线推理（has_rule 跳过 240 条纯模型题，rule_only 分数零差异且提速 30%）+ 规则评测
python -m maxife_lab.generate --model-name Qwen/Qwen2.5-3B-Instruct --maxife-dir third_party/MaXIFE --languages mvp6 --prompt-filter has_rule --max-new-tokens 768 --output-dir runs/base_mvp6/preds
python -m maxife_lab.maxife_bridge --maxife-dir third_party/MaXIFE --generations-dir runs/base_mvp6/preds --output-dir runs/base_mvp6/eval --languages mvp6 --judge-mode rule_only

# Stage 2：防泄漏候选池 + 一次性冻结特征提取
python -m maxife_lab.data_pool --maxife-dir third_party/MaXIFE --output-dir data --tokenizer-name Qwen/Qwen2.5-3B-Instruct
python -m maxife_lab.features --pool data/candidate_pool.jsonl --model-name Qwen/Qwen2.5-3B-Instruct --output-dir features/qwen3b

# Stage 3：严格 token 预算选样（纯 CPU）
python -m maxife_lab.selectors --pool data/candidate_pool.jsonl --features features/qwen3b/features.npz --output-dir selections --methods random_quota length_top kcenter lang_separability ql_select --budgets 0.05 0.125 0.25 --seeds 42

# Stage 4 & 5：LoRA 训练 + 统计分析与教授汇报
python -m maxife_lab.train_lora --model-name Qwen/Qwen2.5-3B-Instruct --pool-file data/candidate_pool.jsonl --indices-file selections/ql_select_b12p5pct_s42/selected_indices.json --output-dir runs/ql_select_b12p5pct_seed42
python -m maxife_lab.analysis --runs-dir runs --baseline-name base_zero_shot_mvp6 --judge-mode rule_only --prep-telemetry features/qwen3b/prep_telemetry.json --output-dir analysis/mvp6
```
