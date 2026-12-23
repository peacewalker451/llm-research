# Google Colab Pro+ 实战操作指南：MaXIFE + LoRA + QL-Select

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peacewalker451/llm-research/blob/main/notebooks/Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb)

本指南面向**本地无 GPU、使用 Google Colab Pro+** 开展修士阶段真实 LLM 实验的研究者，帮助你从零跑通「基线复现 → 候选池与一次性特征提取 → QL-Select 数据选择 → 预算对齐 LoRA 微调与评测 → 显著性检验 / LaTeX 表格 / 教授进展汇报」的完整闭环。

---

## 1. 准备工作：同步代码到 Google Drive 或 GitHub

### 方式 A（推荐）：通过 GitHub 仓库同步
1. 在本地将 `/root/dev/llm_research` 推送到你的私有或公开 GitHub 仓库（注意不要提交超大缓存或密钥文件）。
2. 在 Colab 中打开 `notebooks/Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb`（可直接从 GitHub 标签页导入，或上传到 Google Drive 后右键 **Open with Google Colaboratory**）。
3. 在 Notebook **Cell 2** 中填入你的 `GITHUB_REPO_URL`，运行时会自动拉取最新代码并克隆 `OPPO-Mente-Lab/MaXIFE`。

### 方式 B：打包压缩包上传 Google Drive
1. 在本地打包（排除缓存目录）：
   ```bash
   cd /root/dev
   zip -r llm_research_maxife.zip llm_research \
     -x "llm_research/**/__pycache__/*" "llm_research/third_party/MaXIFE/.git/*"
   ```
2. 将 `llm_research_maxife.zip` 上传至 Google Drive 的 `MyDrive/llm_research_maxife/` 目录。
3. 将 `notebooks/Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb` 上传到同一目录并双击使用 Colab 打开，在 **Cell 2** 中将 `SYNC_MODE = "drive_zip"` 即可自动解压同步。

---

## 2. Compute Units (CU) 省钱策略：CPU vs L4 vs A100

Colab Pro+ 按运行时类型消耗 Compute Units（CU）。**最省 CU 的黄金原则：绝不在 A100 上做 CPU 预处理或数据选择，且所有中间产物全部落盘到 Google Drive！**

| 阶段 | 推荐运行时 | 大致 CU 消耗档位 | 核心任务 |
|---|---|---|---|
| **Stage 2a（构建候选池 + 去重）** | CPU（高内存）或 L4 | 极低（~0.1 CU/h） | 下载 `CohereLabs/aya_dataset` + `Tulu-3 IF`，完成 MaXIFE 防泄漏过滤并写入 Drive |
| **Stage 1（3B 基线推理与规则评测）** | **L4 (24GB)** | 中低（~2 CU/h） | `Qwen2.5-3B-Instruct` bf16 推理 + `rule_only` 评测 |
| **Stage 2b（一次性冻结特征提取）** | **L4 (24GB)** | 中低（~2 CU/h） | 只需跑 **1 次**，把 hidden-state / NLL / 不确定性缓存至 Drive |
| **Stage 3（QL-Select & 全部基线选样）** | **CPU**（或顺手在 L4 上跑 1-2 分钟） | 极低 | 纯数学/向量计算，几分钟内生成所有方法 × 3 档预算的 `selected_indices.json` |
| **Stage 4（3B LoRA 批量训练 + 评测）** | **L4 (24GB)** 或 **A100 (40/80GB)** | L4 性价比最高；A100 适合 7B 模型或全 23 语言冲刺 | 固定 token 预算 LoRA 微调 + MaXIFE 推理与打分 |
| **Stage 5（分析、Bootstrap、报告）** | **CPU** | 极低 | 纯 Python 标准库运行 `maxife_lab.analysis`，输出 Markdown、LaTeX 与 `professor_report.md` |

> **关键提示**：`maxife_lab/config.py` 中的 `detect_gpu_profile()` 会自动检测当前是 T4 (16GB)、L4 (24GB) 还是 A100 (40/80GB)，自动设置推荐精度（`bfloat16`/`float16`）、batch size 和梯度累积步数（保持有效 batch size 稳定在 32）。
> - **L4 (24GB)** 跑 `Qwen2.5-3B-Instruct` 推荐 **bf16 原生 LoRA**（无需 4-bit，训练更快、精度无量化损失）；
> - **T4 (16GB)** 或在 **L4 (24GB) 上跑 7B 模型** 时，请加上 `--use-4bit` 启用 NF4 QLoRA。

---

## 3. 标准执行流程（Stage 1 → Stage 5）与预计耗时

建议先在 `mvp6`（6 语言：英、中、日、印地、祖鲁、马达加斯加）或 `mvp8`（额外加入 2 种严格零样本未见语言：亚美尼亚语、克丘亚语）上完成快速端到端闭环，再扩展到 `all_mono`（23 单语）和 `cross6` / `all_cross`（跨语言）。

1. **Stage 1：基线复现与弱项诊断**
   - 运行 `generate` + `maxife_bridge`（`--judge-mode rule_only`）。
   - Cell 1 的 `run_streaming` 实时转发安装、生成、特征、训练和评测日志。生成每批写入 Drive 后显示该语言剩余任务的完成数、prompts/s、tok/s 和 ETA。特征提取与评审也显示速率和 ETA。
   - Cell 3 默认 `PROMPT_FILTER = "has_rule"`。每语 795 题中有 555 题含规则约束，跳过 240 道纯模型题减少约 **30%** 的生成量。对相同回复，`rule_only` 分数完全一致，统计中的总题数和跳过数会变化。实际节省时间取决于回复长度。
   - Stage 1 和 Stage 4 共用 `MAX_NEW_TOKENS = 768`。长回复可改回 `1024`。将 `MAX_SAMPLES` 设为 `100` 可先试跑每语 100 题，结果存入单独的 `smoke_<语言套件>_100/`。恢复 `None` 后重跑 Cell 3 即可切回完整实验。
   - 默认 HF 按提示长度升序分批以减少左填充，可用 `--no-sort-by-length` 关闭。优先使用 SDPA，不支持时回退到模型默认实现。T4、L4、A100 默认生成批量分别为 8、32、64。
   - 可在 Cell 2 设 `INSTALL_VLLM = True` 尝试提高吞吐量。安装或导入失败会提示并回退到 HF。vLLM 默认每次提交并落盘 128 条（`--vllm-chunk-size`），独立于 HF 的 `--batch-size`。LoRA 推理会自动合并适配器，需要额外的主机内存和临时磁盘空间。
2. **Stage 2：构建候选池与一次性冻结特征提取**
   - 运行 `data_pool` 生成 `candidate_pool.jsonl`（默认 ~4,000–8,000 条多语言+约束混合样本）。
   - 运行 `features` 提取冻结基座最后一层表征与条件 NLL/熵，缓存到 Drive（**只需跑一次，后续所有选样实验直接复用！**）。
   - 预计耗时：4,000 条样本在 L4 上约 **6–12 分钟**，A100 上约 **3–6 分钟**。
3. **Stage 3：QL-Select 与多基线选样**
   - 在 5% (`0.05`)、12.5% (`0.125`)、25% (`0.25`) 三档**严格 token 对齐预算**下，运行 `random_quota`、`length_top`、`kcenter`、`lang_separability`、`ql_select`（及消融变体）。
   - 预计耗时：**1–3 分钟（CPU 即可）**。
4. **Stage 4：预算对齐 LoRA 训练与评测循环**
   - 每组配置运行 `train_lora` + `generate` + `maxife_bridge`。
   - 预计耗时（`Qwen2.5-3B-Instruct`, 2 epochs, `budget=0.125` 约 500–1,000 条样本）：单次 LoRA 训练在 L4 上约 **5–10 分钟**，A100 上约 **2–5 分钟**。
5. **Stage 5：统计检验、ACL LaTeX 表格与教授进展汇报**
   - 运行 `python -m maxife_lab.analysis`，自动输出 `comparison_table.md`、`acl_table.tex`、`professor_report.md` 与 `analysis_summary.json`。
   - 预计耗时：**< 10 秒**。

### 断线恢复（Crash-Proof Resume）机制
Colab Pro+ 长时间挂机或空闲仍可能断开。本套件所有重计算步骤均原生支持断点续跑，且产物直接写入 `/content/drive/MyDrive/llm_research_maxife`：
- **推理阶段 (`generate`)**：逐批 `append` 写入 JSONL，重启后自动跳过已生成的 `key`。
- **特征阶段 (`features`)**：支持增量缓存，已提取完成的样本/分片不会重复前向传播。
- **训练阶段 (`train_lora`)**：默认 `--resume-from-checkpoint auto`，会自动检索 `output_dir` 内步数最高的 `checkpoint-*` 续训；且 Notebook 的 Stage 4 循环会自动检测 `summary.json` 与 `final_adapter/` 是否已存在，已完成的配置自动跳过。

---

## 4. 防泄漏与零样本迁移评估保障

在 `maxife_lab/config.py` 中，MaXIFE 的 23 种单语测试语言与 `CohereLabs/aya_dataset` 的对齐关系已逐一校验：
- **19 种 Aya 可见语言（`SEEN_IN_AYA_LANGUAGES`）**：`bengali`, `chinese`, `english`, `filipino`, `french`, `hindi`, `indonesian`, `italian`, `japanese`, `korean`, `kyrgyz`, `malagasy`, `malay`, `portuguese`, `swedish`, `tamil`, `telugu`, `turkish`, `zulu`。
- **4 种严格零样本未见迁移语言（`UNSEEN_TRANSFER_LANGUAGES`）**：
  - **Armenian (`hy`)** — 低资源、亚美尼亚字母
  - **Georgian (`ka`)** — 低资源、格鲁吉亚字母
  - **Quechua (`qu`)** — 低资源、拉丁字母
  - **Romanian (`ro`)** — 中资源、拉丁字母

`data_pool.py` 会对所有候选样本和 MaXIFE 测试题做 Unicode NFKC 规范化去重，杜绝训练/测试泄漏；`analysis.py` 会将这 4 种未见语言单独汇总为 `Unseen (4)` 列，直接验证数据选择是否真正提升零样本跨语言约束迁移。

---

## 5. 常见 Colab 问题排查（Troubleshooting）

1. **CUDA OOM（显存不足）**
   - 确认开启了梯度检查点（`train_lora.py` 默认开启 `--gradient-checkpointing`）。
   - 将 `--max-length` 从 `1536` 降至 `1024`，或显式传入 `--batch-size 1 --grad-accum 32`。
   - 在 T4 (16GB) 或 7B 模型上务必启用 `--use-4bit`。
   - HF 生成遇到 CUDA OOM 会清理缓存、减半批量并从失败处重试。若单条仍超出显存，请缩短 `MAX_NEW_TOKENS` 或启用 `USE_4BIT`。特征提取单独设置批量。
2. **Hugging Face 下载慢或重复下载**
   - Notebook Cell 1 会将 `HF_HOME` 指向本地高速 SSD（`/content/hf_cache`）避免 Drive I/O 瓶颈；若希望跨重连复用模型权重且 Drive 空间充足（>20GB），可将 `HF_HOME` 改为 `$DRIVE_WORK_DIR/hf_cache`。
   - 访问受限模型时，在 Colab 左侧「钥匙（Secrets）」面板添加 `HF_TOKEN`，不要把 Token 明文写入代码单元或日志！
3. **Google Drive 配额不足**
   - `train_lora.py` 默认 `--save-total-limit 2` 限制历史 checkpoint 数量；确认某个配置已经产出 `final_adapter/` 和 `summary.json` 后，可安全删除其 `checkpoint-*` 中间目录（每个 LoRA checkpoint 约 100–300MB，但全量优化器状态会略大）。
4. **`transformers` / `peft` 版本报错（如 `evaluation_strategy` 或 `tokenizer` 参数变更）**
   - `requirements_colab.txt` 已锁定 `transformers>=4.46.0,<5.0.0`，同时 `train_lora.py` 内置了基于 `inspect.signature` 的 `filter_kwargs_for_callable()`，会自动适配新旧参数名（`eval_strategy` ↔ `evaluation_strategy`、`processing_class` ↔ `tokenizer`、`dtype` ↔ `torch_dtype`）。
5. **可选 Stage 6：零 API 成本跑全 47 类评测**
   - 在 **Cell 8** 指定 `TARGET_RUN_NAME` 并设 `RUN_LOCAL_JUDGE = True`。先复用基座或目标 LoRA 适配器，以 `--prompt-filter all` 按 key 续跑补齐每语 795 题（通常还需 240 题，即使试跑也会取消题数上限）。随后用 `Qwen/Qwen2.5-7B-Instruct` 在 Colab GPU 上完成 11 大类 / 47 子类本地评审，无需支付 OpenAI API 费用。
