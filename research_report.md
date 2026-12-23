# 古月敬之教授研究方向与大模型课题建议

检索日期：2026-10-30。用户画像：修士阶段拟开展研究，本地无 GPU，偏好系统效率或应用研究；因此把 CPU 原型作为预研，把主线按两年修士论文和论文投稿的规模规划。

## 1. 教授与课题组画像

链接对应的是早稲田大学大学院情報生産システム研究科的古月敬之（Takayuki Furuzuki / Jinglu Hu）教授。官方页面列出的传统主线是神经计算，包含神经网络、遗传算法、生物信息学、系统辨识与控制和优化系统；页面还明确列出其邮箱与古月研究室主页（[早稲田教授页](https://www.waseda.jp/fsci/gips/other/2015/07/15/278/)）。

课题组主页把研究表述为“从应用领域自动抽取信息，发展应用特定且高效的计算智能技术”，方法包括深度学习、准线性 ARX 神经网络、准线性 SVM、深度核学习；应用覆盖预测、分类、聚类、控制、数据挖掘、金融和生物信息学（[实验室主页](https://nclab.w.waseda.jp/nclab/index.html)，[研究主题](https://nclab.w.waseda.jp/nclab/research.html)）。准线性 SVM 的关键思想是先用多个局部线性模型近似非线性边界，再在由插值函数形成的多线性特征空间中进行 SVM 优化；这为“局部路由器 + 轻量适配器”提供了直接的方法论连接（研究主题页面的 Quasi-Linear SVM 小节）。

课题组近期工作显示出明显的“高效适配 + 迁移 + 评测”趋势：

* 2022 年的深度准线性核用于缺失值非线性回归、半监督/少样本学习与对比学习，说明其擅长在数据不足和分布变化下设计结构化模型（[论文列表](https://nclab.w.waseda.jp/nclab/achievement.html)）。
* 2025 年 KSEM 论文 **MMtuning** 提出多适配器的多模态大模型 PEFT，并同时学习 multimodal skill allocation matrix；在 ScienceQA 和 Visual7W 上，以相同参数量获得更高 sample efficiency（[Waseda Pure 条目与摘要/DOI](https://waseda.elsevierpure.com/en/publications/mmtuning-an-advanced-multi-adapter-framework-forefficient-multimo/)，DOI: `10.1007/978-981-95-3055-7_5`）。
* 2025 年 ACL 论文 **MaXIFE** 由 Yile Liu、Ziwei Ma、Xiu Jiang、Jinglu Hu 等完成，覆盖 23 种语言、1,667 个可验证指令任务，结合规则和模型评估，直接对应多语言 LLM 指令跟随（[ACL 正式页面](https://aclanthology.org/2025.acl-long.698/)，[官方代码仓库](https://github.com/OPPO-Mente-Lab/MaXIFE)）。仓库说明有 23 个单语数据集、22 个跨语言数据集，输出 strict/loose 分数及 47 个指令子类别。
* 早稲田 2025 年实验室介绍明确写出研究范围已扩展到预训练模型微调、知识迁移、表征学习内部原理、多模态理解/推理/生成，并说明实验室有十数台 CPU/GPU 服务器、每周研讨会和每月至少一次教授个别指导（[官方实验室介绍](https://www.waseda.jp/fsci/gips/news/2025/12/02/32707/)）。这与修士阶段先完成小规模复现、再扩展到完整算法和系统评估的路径相符。

实验室公开的硕士论文题目能更直接地判断修士课题的尺度：2026 年有 **MaXIFE** 多语言指令跟随评测和 **DJRAG** 高风险法律领域动态 RAG；2025 年还有少样本、视频语言模型、扩散 Transformer、知识蒸馏和联邦零样本等题目；更早的硕士题目包括准线性核、局部偏置和不均衡分类（[硕士论文题目列表](https://nclab.w.waseda.jp/nclab/research_master.html)）。这说明修士阶段可以做完整的算法/系统论文，且“把 MaXIFE 作为评测、把效率问题放在微调数据或适配器上”会自然接上现有积累。

从论文谱系看，适合修士阶段切入的交集不是“重新训练一个更大的模型”，而是把教授已有的局部模型/核方法、少样本与迁移学习，接到课题组已经出现的 MaXIFE 多语言评测和参数高效微调上。相比直接再做一个 LoRA 路由器，数据选择方向更容易形成清晰的效率问题，也更容易避开已有动态专家路由工作的同构。

## 2. 建议课题

暂定题目：**准线性核驱动的多语言指令微调数据选择与预算自适应 PEFT（Quasi-linear Kernel Guided Data Selection for Budgeted Multilingual Instruction Tuning）**。

核心问题是：在同一个多语言基座和固定训练 token 预算下，能否用准线性核表征挑出更有价值的指令样本，使低资源语言和困难约束得到更好的覆盖，并减少 LoRA 微调时间、显存和数据准备成本？MaXIFE 只作为严格的评测基准，不重复构造 benchmark。

方法草案：

1. 用冻结基座的 hidden-state、语言、指令类别、脚本和约束类型构造候选样本表征；候选样本可以来自 MaXIFE 的训练集和额外的公开指令数据。
2. 用全局线性项加 RBF 局部项表示样本在“语言×任务×约束”空间中的局部边界：`s(x)=uncertainty_global(x)+disagreement_local(x)+coverage_gain(x)`。
3. 在固定 token 预算下做带语言/指令类别配额的贪心选择，得到 5%、12.5%、25% 三档 coreset；配额防止高资源英语样本挤占低资源语言和机械约束。
4. 只用选中的样本训练 LoRA/IA3，比较随机、长度过滤、embedding k-center、LangGPS 类语言可分性选择和准线性核选择；报告质量—训练成本 Pareto 曲线。
5. 若数据选择有效，再把被选样本按局部区域分成 3–6 个轻量适配器，作为可选扩展。适配器路由是第二阶段，不是论文唯一贡献。

### 为什么与已知工作不重复

这不是“已证明的新颖论文”，而是经过近邻检索后的可检验假设。已有工作已经覆盖多模态多适配器技能分配、Mixture-of-LoRAs、X-LoRA、动态 LoRA 路由以及多语言 MoE 路由（[MMtuning](https://waseda.elsevierpure.com/en/publications/mmtuning-an-advanced-multi-adapter-framework-forefficient-multimo/)、[Mixture-of-LoRAs](https://aclanthology.org/2024.lrec-main.994.pdf)、[X-LoRA](https://arxiv.org/abs/2402.07148)、[LD-MoLE](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6a39cf3b666f8bdb2223f253981f3869-Abstract-Conference.html)）。数据选择也已有 [LangGPS](https://ojs.aaai.org/index.php/AAAI/article/view/40743)、[LESS](https://aclanthology.org/2024.findings-acl.623.pdf) 和 coreset selection 工作。因此不能把“按 embedding 选数据”或“多个 LoRA + router”本身当创新。

可主张的差异必须同时满足并由消融证明：

* **场景差异**：以 MaXIFE 的 23 语言、47 类约束作为数据选择目标，不再重复 MaXIFE 的评测贡献。
* **结构差异**：选择分数由准线性核的全局不确定性、局部模型分歧和覆盖增益组成，并带语言/约束配额，不是单一语言可分性或长度过滤。
* **系统目标**：固定最终 token 预算，直接测训练 token、墙钟时间、峰值显存、数据准备时间和质量—成本 Pareto。
* **可扩展性**：在数据选择有效后才加入局部 LoRA 专家，避免把已有路由工作重新命名。

在提交论文前，必须用 Semantic Scholar/OpenAlex/ACL Anthology/Google Scholar 对题目、方法关键词和引用链做最后一次截止日期检索；若出现同构的“kernel-based multilingual LoRA router”，应把贡献收窄为校准、低资源迁移或推理服务优化。

## 3. 真实实验设计

### 数据与划分

* 训练：MaXIFE 的英语/高资源语言子集 + 少量目标语言；将 11 类、47 个指令子类别分层采样。
* 开发：按语言和指令类别分层，不能随机切分翻译对，避免平行样本泄漏。
* 测试：官方 MaXIFE 的单语和 cross-lingual 集合；报告 23 语言宏平均、低资源宏平均、每类 strict/loose、跨语言增益。
* 可增加 Multi-IF 或 XIFBench 作为外部测试，但不把外部数据混入训练（[Multi-IF 代码](https://github.com/facebookresearch/Multi-IF)，[XIFBench](https://arxiv.org/abs/2503.07539)）。

### 对照与消融

1. 冻结基座 + 无适配器；单一 LoRA；每语言 LoRA + oracle 语言标签；普通线性 router；普通 MLP router；准线性 router。
2. 固定总可训练参数和训练 token；3 个随机种子，报告均值和 95% bootstrap CI。
3. 去掉 RBF 局部项、去掉跨语言一致性、去掉负载均衡、hard top-1/soft top-2、不同锚点数和带宽。
4. 系统指标：首 token 延迟、每秒 token、额外显存、适配器加载时间、路由器 CPU/GPU 占用；质量指标：strict/loose、ECE、路由熵、专家利用率和语言间方差。

### 修士两年路线

* **M0（入学后 0–3 个月）**：复现 MaXIFE、MMtuning 和至少一种 Mixture-of-LoRA 基线；建立 23 语言/47 类约束的防泄漏数据划分，完成 CPU 原型、多随机种子和路由可视化。
* **M1（4–8 个月）**：在 1.5B–3B 多语言模型上实现 QL-Select，比较随机、长度过滤、k-center、LangGPS 类选择和准线性核选择；固定 LoRA token 预算，完成第一轮方法消融。
* **M2（9–14 个月）**：扩大到 7B 级模型或第二个多语言模型复验，加入低资源语言/约束配额、未见语言×任务组合和 3–5 个随机种子；研究选择分数与验证损失、质量—训练成本 Pareto 的关系，形成论文主体。
* **M3（15–20 个月）**：做数据管线和服务系统实验，包括样本去重、缓存、动态适配器加载、batch 内异构路由、首 token 延迟和吞吐；增加外部测试集（Multi-IF/XIFBench）。
* **M4（21–24 个月）**：整理理论/经验结论、失败案例、开源代码和论文。若准线性选择分数没有稳定优势，保留“多语言指令微调的数据效率与覆盖分析”作为修士论文题目，不强行声称新模块。

### 修士级研究问题与可交付贡献

建议把论文问题写成三个可证伪的假设：

* **H1（数据效率）**：在相同 LoRA 训练 token 下，准线性核选择比随机、k-center 和语言可分性选择取得更高的 MaXIFE 宏平均 strict/loose 分数。
* **H2（公平覆盖）**：加入语言/约束配额后，低资源语言和机械约束的最差分位数提升，而高资源英语性能不显著下降。
* **H3（系统效率）**：在达到同一质量阈值时，选择后的训练总时间、峰值显存和数据读取量下降，形成稳定的质量—成本 Pareto 优势。

论文至少应包含一个方法贡献（准线性核选择分数和配额贪心算法）、一个系统贡献（预算化 LoRA 微调管线和成本测量）和一个实证贡献（低资源语言/约束覆盖分析）。可以给出选择器的时间复杂度、内存复杂度和近似误差；若能把局部核分歧与验证损失下降建立统计关联，会显著提升修士论文的理论完整性。

## 4. 已完成的最小试跑

已执行：

```bash
python llm_research/quasilinear_router.py --seed 7 --epochs 800
```

输入为 1,600 个训练样本和 320 个刻意留出的语言×任务组合，训练只用 NumPy CPU。结果保存在 [`results.json`](./results.json)，代码在 [`quasilinear_router.py`](./quasilinear_router.py)。

| 路由器 | 训练准确率 | 训练 NLL | 留出组合准确率 | 留出组合 NLL | ECE（留出） | 训练时间 |
|---|---:|---:|---:|---:|---:|---:|
| 线性 | 0.879 | 0.414 | 0.063 | 2.516 | 0.694 | 0.29 s |
| 准线性核 | 0.882 | 0.399 | 0.069 | 2.572 | 0.694 | 6.14 s |

这个试跑没有证明准线性路由器能解决组合外推：训练集略有改善，但留出组合仍接近失败，而且置信度明显过高。这是有价值的负结果，说明真实课题必须把“跨语言一致性、校准和未见组合划分”作为一等目标，不能只在随机 IID 切分上报告平均准确率。下一步应先改进合成数据和路由损失，再租 GPU 做小模型实验；当前结果不足以声称方法有效。

我又用 seed=1 和 seed=21 重跑了同一配置；两次留出组合准确率分别为 0.022 和 0.025，准线性模型没有稳定超过线性模型。这进一步支持“先修正路由目标和数据划分，再做真实 LLM 试验”的判断，而不是把一次偶然的训练集提升当成结论。

随后又在独立的 Python 3.10 环境中安装 CPU PyTorch、Transformers、PEFT 和 SentencePiece，运行了 [`real_toy_router.py`](./real_toy_router.py)。该脚本加载真实的 Hugging Face mBART 架构（`hf-internal-testing/tiny-random-mbart`），冻结基座，只训练低秩残差适配器和线性/准线性路由器；训练 160 条合成样本，留出 32 条语言×任务组合，使用 A/B 约束生成的选定 token 损失避免 CPU 上计算 250k 词表的完整 softmax。三种子（1、7、21）均在训练集达到 100% 路由标签准确率，但留出组合路由准确率为 0，答案准确率约 0.50–0.53，且路由最大概率接近 1。这说明当前路由器记住了语言/任务组合而没有外推；它验证了真实 Transformer 的适配器、路由和反向传播管线，同时给出一个必须在修士课题中解决的失败模式。由于 checkpoint 是随机 tiny 模型，这次运行不用于宣称语言性能提升。

针对修士级主线，我又运行了 [`kernel_selection.py`](./kernel_selection.py)，在 6 语言×4 任务的合成指令池上，以约 25% 样本预算比较随机配额、farthest-point 和准线性核选择。三种子下，准线性方法的测试准确率分别为 0.808、0.827、0.743；随机配额为 0.778、0.799、0.740；farthest-point 为 0.777、0.824、0.733。它在两个种子上略好、一个种子持平，尚不足以证明优势，但比旧的路由器试跑更直接地检验了“固定训练预算下的数据选择”假设。完整结果保存在 [`kernel_selection_results.json`](./kernel_selection_results.json)；下一步应换成真实 LoRA 微调和 MaXIFE，而不是继续优化合成数据上的分数。

## 5. 风险与停止条件

主要风险是数据选择领域也在快速增长，导致方法层面重复；另一个风险是 MaXIFE 的模型评估部分需要 API 或较强评审模型。停止/转向条件是：在严格 token 对齐后，准线性选择在至少 3 个种子、两个外部测试集上没有稳定收益，或只带来质量提升却增加明显数据处理成本。此时应把题目改成“多语言指令微调的数据效率与覆盖分析”，以实证分析为主，不硬凑新模块。

## 6. 可替代的修士课题候选

下面的候选都保留教授的“局部模型/核方法 + 数据不足 + 应用效率”脉络，但创新风险和工作量不同。

1. **多语言约束跟随的校准适配器**（推荐度：A-，相似度风险：中高）。用 MaXIFE 的 47 类约束训练一个轻量 confidence head 或 LoRA 校准层，预测“模型是否真的满足约束”，必要时触发重试、翻译或人工检查。已有研究发现多语言指令微调会提高置信度但不一定提高准确率，且中间层表征可能比最终层更适合校准（[EACL 2026 multilingual calibration](https://aclanthology.org/2026.eacl-short.1/)，[EMNLP 2026 intermediate representations](https://aclanthology.org/2026.emnlp-main.958/)）。你的差异应限定为低资源语言的**约束级**校准和低成本 abstention，不做泛化的 calibration survey。

2. **准线性核驱动的动态 RAG 检索预算**（推荐度：B+，相似度风险：中高）。让核路由器根据查询不确定性、语言和证据覆盖决定是否检索、检索多少文档，并将教授实验室已有的 DJRAG 方向延伸到低资源多语言法律/技术文档。动态 RAG 已有“是否检索”和“动态 k”工作，因此必须用 MaXIFE 风格的多语言约束、证据覆盖和单位请求成本作为新变量（[DynamicRAG](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f69d2246a85e28c3e63dee3daf8d4af0-Abstract-Conference.html)，[RJAG](https://aclanthology.org/2025.ccl-1.73/)）。

3. **LLM 辅助的准 ARX 系统辨识与工况切换**（推荐度：A-，相似度风险：中）。把 LLM 放在“工况语义识别/模型选择”位置，数值预测和控制仍由准 ARX、SVM 或 MPC 完成；研究少量异常样本、工况变化和控制延迟下的模型切换。这个方向与教授早期系统辨识/控制最贴合，也有近期 LLM 驱动多工况辨识与预测控制工作可作对照（[实验室准 ARX 研究](https://nclab.w.waseda.jp/nclab/research.html)，[LLM-MOCIPC](https://www.sciencedirect.com/science/article/pii/S1568494625009858)）。创新点应放在“LLM 只做语义工况识别、经典控制保证稳定性”，避免让 LLM 直接输出控制动作。

4. **多语言指令数据的语言—约束公平预算分配**（推荐度：A， 相似度风险：中）。不设计新路由器，而是研究固定训练预算如何在语言、脚本、指令类别之间分配；用准线性局部分区识别最容易失败的语言×约束单元，再把 token 预算动态分给这些单元。它是当前 QL-Select 的更偏实验/系统版本，适合没有 GPU 的前期研究；可与 LangGPS、MaXIFE 和 M-IFEval 对照（[LangGPS](https://ojs.aaai.org/index.php/AAAI/article/view/40743)，[M-IFEval](https://aclanthology.org/2025.findings-naacl.344/)）。

5. **MMtuning 的数据效率扩展**（推荐度：B+，相似度风险：中高）。不重新提出多适配器结构，而是研究在 ScienceQA/Visual7W 上用准线性核选择少量图文样本，是否能保持 MMtuning 的 sample efficiency，同时降低训练和显存。优点是与教授团队已有论文直接衔接；缺点是与 MMtuning 过于接近，必须明确贡献是预算化数据选择和跨任务泛化（[MMtuning](https://waseda.elsevierpure.com/en/publications/mmtuning-an-advanced-multi-adapter-framework-forefficient-multimo/)）。

6. **低资源生物信息学指令模型的参数高效适配**（推荐度：B， 相似度风险：中）。结合教授实验室的蛋白质功能预测/生物信息学积累，用蛋白序列语言模型加 LoRA 完成少样本功能问答或功能分类；研究准线性核如何选择最有信息量的序列—标签样本。它的应用价值强，但数据许可、领域知识和评价设计要求更高，适合作为有生物信息学合作资源时的备选。

7. **适配器冲突检测与可解释合并**（推荐度：B-，相似度风险：高）。训练语言/任务 LoRA 后，用核空间的局部距离和梯度冲突预测哪些适配器可以合并、哪些必须隔离，再评估合并后的质量—显存收益。这个题目容易撞上 Mixture-of-LoRAs、X-LoRA 和动态路由工作，除非能提供严格的冲突判据和真实服务收益，否则不建议作为首选。

8. **面向工业日志的 LLM 异常解释与控制建议**（推荐度：B， 相似度风险：中）。沿用教授的数据挖掘、异常检测和控制方向，用小型 LLM 把日志/时序异常转成可验证的故障假设，再由准线性模型给出数值评分；实验指标包括检测延迟、误报率、解释一致性和人工复核时间。它的应用落地清晰，但需要真实日志或合作数据。

优先顺序建议是：**QL-Select 数据选择 → 语言/约束公平预算分配 → 多语言校准适配器 → LLM 辅助准 ARX 控制**。应避开“通用聊天机器人”“普通 RAG 问答”“只换一个 LoRA 路由器”这类难以证明新颖性的题目。

## 7. 面向 CCF-A 的投稿重构

截至 2026 年 3 月发布的 CCF 第七版目录，人工智能方向的 A 类会议包括 ACL、AAAI、NeurIPS、CVPR、ICCV、ICML 和 IJCAI；CCF 同时明确，只有 Full/Regular paper 计入目录，Short、Findings、Demo、Workshop 等形式不计入（[CCF 人工智能目录](https://www.ccf.org.cn/Academic_Evaluation/AI/)，[第七版目录说明](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml)）。对本课题而言，**ACL A 是最匹配的主目标**；AAAI/IJCAI 可作为跨领域备选，NeurIPS/ICML 只有在理论和方法普适性明显增强后才适合。

建议把论文重构为：**Constraint-Aware Budgeted Multilingual Instruction Tuning via Quasi-Linear Kernel Coreset Selection**。论文必须回答一个清楚的问题：在相同训练 token、LoRA 参数和 GPU 时间预算下，是否能通过局部核分歧与语言/约束覆盖选择数据，让多语言指令跟随更好？

投稿级最低证据应包括：

1. 至少两个模型规模（例如 1.5B/3B 或 3B/7B），至少 3 个随机种子；
2. MaXIFE 主评测，M-IFEval 或 Marco-Bench-MIF 外部评测；
3. 全量数据、随机配额、长度过滤、k-center、LangGPS 类选择和 QL-Select 六组对照；
4. 5%、12.5%、25%、50% 四个预算点，报告质量、训练 token、墙钟时间、峰值显存和数据读取成本；
5. 语言级、约束级和未见语言×约束组合的分解结果，避免只报总体平均分；
6. 消融全局项、局部 RBF 项、覆盖项、配额项和 LoRA/全参数训练方式；
7. 发布代码、选择索引、配置、随机种子、评测脚本和失败案例。

目前的 NumPy 和 tiny Transformer 试跑只属于可行性证据，距离 CCF-A full paper 还有真实模型、真实数据、外部基线和多种子统计四个主要缺口。不能把当前 2 个百分点左右的合成数据提升直接写成论文结论。
