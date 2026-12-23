# 课题原型：准线性核驱动的多语言指令微调数据选择

这个目录是根据古月敬之教授团队的研究脉络构建的修士课题预研原型。主线是用准线性核从多语言指令池中选择小规模、高覆盖的数据子集，在固定 LoRA 训练预算下提高低资源语言和困难约束的性能。适配器路由保留为第二阶段扩展。CPU 原型只用于筛选假设，修士论文需要在真实多语言 LLM、MaXIFE 和系统效率指标上完成验证。

## 运行

```bash
python llm_research/quasilinear_router.py --seed 7 --epochs 800
```

脚本只依赖 Python 3 和 NumPy。它会生成 `llm_research/results.json`，并打印线性路由器、准线性路由器在分布内和跨语言组合测试集上的准确率、NLL、ECE 及训练时间。数据选择预研运行：

```bash
python llm_research/kernel_selection.py --seeds 1 7 21 --budget-fraction 0.25
```

它会生成 `llm_research/kernel_selection_results.json`，比较随机配额、farthest-point 和准线性核选择的固定预算效果。

如果安装了 PyTorch、Transformers 和 SentencePiece，还可以运行真实的冻结 seq2seq 模型 smoke test：

```bash
HF_HOME=/tmp/hf-cache /tmp/llm-venv/bin/python llm_research/real_toy_router.py --epochs 80 --seeds 1 7 21
```

该脚本下载 `hf-internal-testing/tiny-random-mbart`，冻结模型，只训练低秩残差适配器和线性/准线性路由器。它使用合成的四语言、三任务约束数据和未见语言×任务组合，目的是验证真实 Transformer 的反向传播和评估管线；随机 tiny checkpoint 的结果不能代表真实语言能力。

## 如何升级为修士论文级真实 LLM 实验

1. 先用 Qwen2.5-1.5B/3B-Instruct 做快速迭代，再用 7B 级模型或第二个多语言模型复验；只训练 LoRA/IA3 适配器，比较完整数据和 QL-Select 子集。
2. 先训练三个专家：通用指令、格式/约束指令、低资源语言指令。路由器输入使用基座最后一层的 mean pooling，并加入语言无关的句向量特征。
3. 用 MaXIFE 的训练/开发划分训练，测试严格保留未见的语言-任务组合。评测使用 MaXIFE 官方 evaluator 的 strict/loose 分数，并报告每语言、每指令类别、跨语言迁移和校准误差。
4. 对照至少包含全量数据、随机配额、长度过滤、embedding k-center、LangGPS 类语言可分性选择和 QL-Select；总训练 token、LoRA 参数、随机种子和推理 token 数必须匹配。
5. 把低资源/约束覆盖、质量—训练成本 Pareto 和数据准备成本作为论文主结果；报告 3–5 个随机种子、bootstrap 置信区间和外部测试集。若 QL-Select 有稳定收益，再加入多适配器路由作为扩展。

真实实验需要额外安装 `torch transformers peft datasets accelerate`，并遵守模型和 MaXIFE 数据许可。原型结果只证明路由器的可训练性，不等同于 LLM 性能结论。

## Google Colab Pro+ 真实大模型实验套件（`maxife_lab`）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peacewalker451/llm-research/blob/main/notebooks/Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb)

现已搭建面向 **Google Colab Pro+（L4 / A100）** 的完整真实 LLM 复现与 QL-Select 实验工程，保留上述 CPU 原型不变，新增如下核心入口：

* 操作指南：[`COLAB_GUIDE.md`](./COLAB_GUIDE.md)
* 一键实验 Notebook：[`notebooks/Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb`](./notebooks/Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb)
* 依赖清单：[`requirements_colab.txt`](./requirements_colab.txt)
* 模块包 [`maxife_lab/`](./maxife_lab/)：
  * `maxife_lab.generate` + `maxife_lab.maxife_bridge`：官方 `OPPO-Mente-Lab/MaXIFE` 断点续跑推理与评测桥接（支持零成本 `rule_only`、本地开源 `local_judge` 和现代 `openai_api` 三种模式）。
  * `maxife_lab.data_pool` + `maxife_lab.features` + `maxife_lab.selectors`：`CohereLabs/aya_dataset`（19 种可见语 + 4 种严格零样本未见迁移语 `hy/ka/qu/ro`）与 `Tulu-3 IF` 防泄漏候选池、一次性冻结特征提取、严格 token 预算对齐的 QL-Select 与全部 6 组基线及消融。
  * `maxife_lab.train_lora` + `maxife_lab.analysis`：TRL-free 断点续训 LoRA/QLoRA 训练器，以及 Paired Bootstrap 显著性检验、Pareto 前沿、ACL LaTeX 表格和教授进展汇报生成器。

本地（无需 GPU/PyTorch）即可运行全套回归与端到端集成测试：

```bash
python3 -m unittest discover -s tests -v
```
