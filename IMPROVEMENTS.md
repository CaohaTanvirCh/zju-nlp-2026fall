# 改进汇总：从 83.77% 到 91.36%（Stage A / B1 / B2 / 归因对照）

本文件合并了 Stage A（ParallelTrie 推理与复现）、Stage B1（全量数据 SFT）、Stage B2（全分支训练、Query-Context KL、语义困难负例、课程顺序扰动）以及 2×2 归因对照的结果。`report/` 目录中的原始大作业报告仍是旧版（最高 83.77%），最新实验结论以本文件为准。

## 0. 一句话结论

在 BANKING77 官方测试集（3,080 条）上，**最佳单模型从原始版本的 83.77% 提升到 91.36%**（Macro-F1 `0.8373 → 0.9137`，相对错误数下降约 46.8%）。这个结果是“全量 9,003 条训练 + 更多步数 + attention+MLP LoRA + 全分支 HardNeg + Query-Context KL 的整个组合”的收益；**2×2 归因证明 MLP 容量和训练 epochs 各自都有正作用，但二者显著次可加**。

## 1. 结果总览（BANKING77，n=3,080）

| 版本/模型 | Val Acc | Test Acc | Macro-F1 | ECE（原→校准） | PPL | BoolQ |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| 原始最佳 `Tree+RandomNeg+KL`（云端原始） | 81.50% | 83.77% | 0.8373 | 0.0163→0.0165 | 56.16 | 58.4% |
| 原始 `SFT-LoRA (Trie)`（本地复核） | 82.90% | 82.79% | 0.8279 | 0.0313→0.0140 | 55.34 | 64.0% |
| Stage B1 `b_full_sft`（9,003，2ep） | 87.50% | 88.38% | 0.8837 | 0.0184→0.0130 | 59.43 | 38.4% |
| Stage B2 `b2_full_allbranch_hardneg_kl` (attn2) | 88.50% | 88.28% | 0.8827 | 0.0259→0.0124 | 58.48 | 48.2% |
| Stage B2 `b2_full_allbranch_hardneg_kl_mlp` (mlp3，主模型) | **91.60%** | **91.36%** | **0.9137** | 0.0498→0.0141 | 79.75 | 66.6% |
| 归因 `b2c_attn3`（attention，3ep） | 90.70% | 90.45% | 0.9044 | 0.0477→0.0174 | 59.90 | 65.2% |
| 归因 `b2c_mlp2`（attention+MLP，2ep） | 90.20% | 90.62% | 0.9063 | 0.0349→0.0128 | 68.69 | 52.6% |

- 主模型相对原始最佳：**+7.59pp**，配对 McNemar `p=9.82e-40`；相对原版 SFT：**+8.50pp**（`p=3.23e-49`）。
- 相对 B1：**+2.99pp**，`p=2.64e-10`。
- 主模型的 ECE 经温度缩放（`T*=1.42`）为 **0.0141**；原始版本为 0.0165（本地 Stage A 同口径）。
- 双模型集成（主模型 + attn2）Test 91.62%，但只比主模型高 +0.26pp，`p=0.291`，**不显著**，仅作探索性结果。
- 主模型的 **PPL 79.75** 是真实的泛化代价；不要宣称整体能力提升。BoolQ 66.6% 与原始最佳 67.0% 基本持平。

## 2. Stage A：ParallelTrie 推理与全量本地复核

- `src/engine.py` 新增 **`ParallelTrieEngine`**：在 suffix 后拼接 8 个首位桶 token，用 4D 树掩码在**一次前向**中取得全部 77 类精确概率，替代 8 步串行 `DynamicCache.crop()`。
- `src/trie.py` 新增向量化 `batch_log_probs_depth1()`；`src/config.py` 在 ≤10GiB 显存时自动用 `eval_batch_size=16`，避免 WDDM 分页。
- RTX 4060 Laptop 8GB 实测（batch16）：Generative AR 31.24ms/样本、Cached Trie 39.18ms/样本、**Parallel Trie 6.54ms/样本**；相对 Cached **5.99×**，相对 AR **4.78×**。在线 bs=1 为 30.62ms/样本（相对 Cached 7.65×）。
- 等价性：FP32 Parallel vs Uncached `max_abs_diff=8.76e-6`，FP16 `0.008949`，Top-1 一致率均 100%。
- 7 组原云端 LoRA 的本地全量复核：Trie Acc 偏差均在 ±0.07pp 内（SFT Gen AR -0.17pp）；一般 PPL 59.098 vs 59.099、BoolQ 56.8% vs 57.0%。
- 修正了生成式评测中**训练有 `Best answer: [` 触发前缀、生成式评测却没有**的问题：SFT 生成式 73.99% → 加同款前缀 76.43%；与 Trie 的差距从 8.80pp 收窄为 6.36pp（仍显著）。后续 B2 增加了三层 Prompt 对齐控制。
- 同时修正复现口径：`03_train_models.py` 不再按本机测速决定训练集，改为显式 CLI；`run_cloud_all.sh` 的打包包含 adapter 权重；新增逐样本预测与 McNemar/配对 Bootstrap。

## 3. Stage B1：全量 9,003 数据 + 2× 更新步数

- `b_full_sft`：全量 9,003 条、2 epochs、attention LoRA；Test **88.38%**、Macro-F1 0.8837、NLL 0.4624。
- 增益主要来自数据量（4,556→9,003，约 1.98×）和 optimizer steps（570→1,126，约 1.98×），不是某个新 loss 算法。
- 代价：BoolQ 从原版 SFT 的 64.0% 跌到 38.4%（`pred_1_rate=2.2%`），PPL 从 55.34 升至 59.43；属于强银行域适配后的跨任务坍塌。这直接促使 Stage B2 引入 Query-Context KL。

## 4. Stage B2：训练算法修复与完整组合

`src/trainer.py` 在兼容旧接口的前提下新增：

1. **1-Pass 全分支 4D 树训练**：一次可微前向得到 `[B,77]` 的精确 `log P_Trie(y|x)`；修复旧 `sub_trie.path_loss` 对跨十位桶负例只利用根分支、不能利用其 depth-1 概率的问题。全分支损失采用候选子集上的精确条件交叉熵。
2. **Query-Context KL**：锚点为最后 4 个真实 query token + `Best` / `answer` / `:` 三个模板 token，严格排除决策根 `' ['`；用冻结基座预缓存 Top-256 + 尾桶分布（探针 KL 误差约 0.0039），并修复 `model.train()` 下前缀 KV 的随机 dropout 被冻结的问题。
3. **二阶段语义 HardNeg**：从 `b_full_sft` 验证集预测挖掘每类 15 个困难负例（与旧零样本负例平均只重合 4.44/15），替代基座偏置驱动的旧负例集合。
4. **课程式顺序扰动**：按 epoch 混合标准序 / 循环移位 / 全随机置换，配合同款全分支损失与在线 Query-Context KL；旧版每 batch 全新置换导致的 64.25% 崩盘降到 84.09% 标准序、4 序均值 74.15%、翻转率 27.60%（Cyclic-4 均值 84.20%、翻转率 12.87%）。
5. **显存安全梯度累积**：`micro_batch_size=8 × grad_accum=2`，等效 batch=16，8GB 4060 不再 WDDM 换页；全量 9,003 的 2 epochs 约 8 分钟。

Stage B2 的完整组合（9,003，3 epochs，attention+MLP LoRA，allbranch HardNeg + KL β=.10）达到 **91.36%**（2,814/3,080），NLL 0.4203，Brier 0.1400，Confusable-F1 0.9265。配对检验：

- vs 原版 SFT：+8.57pp（`p=3.23e-49`）；vs RandomNeg：+7.60pp（`p=9.82e-40`）。
- vs 同损失 attention-only 2ep：+3.08pp（`p=6.37e-12`）。
- Prompt 对齐控制（主模型，n=3,080）：无 trigger 85.81%，只对齐 trigger 89.58%，100% 相同 Prompt 的 Greedy AR **90.06%**，ParallelTrie **91.36%**（40 胜 0 负，`p=1.82e-12`）——Trie 的推理优势在 Prompt 完全对齐后仍显著。
- 12 类工具路由：主模型校准概率的全覆盖准确率 95.58%（原始 HardNeg 89.84%）；τ=.90 覆盖 89.06% 且选择性准确率 98.91%。

## 5. 2×2 归因：增益到底来自 MLP 还是 epochs？

四个单元固定 9,003 条、allbranch_hard_neg、full-SFT HardNeg、Query-Context KL β=.10、micro_batch=8、seed=42，只改变 LoRA 目标与 epochs：

| 单元 | LoRA | Epochs | Test Acc |
| :--- | :--- | ---: | ---: |
| attn2 | attention | 2 | 88.28% |
| attn3 | attention | 3 | 90.45% |
| mlp2 | attention+MLP | 2 | 90.62% |
| mlp3（主模型） | attention+MLP | 3 | **91.36%** |

- 2 epochs 时加 MLP：+2.34pp（`p=1.87e-7`）；3 epochs 时加 MLP：+0.91pp（`p=0.0358`）。
- attention-only 加第 3 个 epoch：+2.18pp（`p=1.08e-6`）；MLP 加第 3 个 epoch：+0.75pp（`p=0.0617`，不显著）。
- `attn3` 与 `mlp2` 几乎打平（90.45% vs 90.62%，`p=0.758`）。
- **交互项 −1.42pp**（Bootstrap 95% CI `[−2.56, −0.29]`）：两者有独立正作用，但同时用时收益次可加。

所以正确表述是“**容量与训练预算都起作用，收益重叠**”，既不是“单纯 MLP”，也不是“单纯多 1 个 epoch”。该 2×2 没有拆解 allbranch / HardNeg / KL 相对 SFT 的贡献；四格的这些部分是共同的。

## 6. 局限与边界

- 主模型 PPL 79.75 明显劣于原版 SFT 的 55.34；91.36% 是 BANKING77 域内指标，不是整体能力提升。
- 单 seed=42，无重训方差；p 值只反映测试集抽样不确定性。测试集已在多阶段使用，后续结果属于探索性，不宜继续反复看测试集选型。
- 验证集既被用于挖掘 full-SFT HardNeg，也被用于选型，Val 91.60% 会偏乐观；更可信的主证据是 Test 91.36%。
- 2×2 的交互是负的，说明继续单纯加容量/epoch 的边际收益可能下降。
- 最佳双模型集成 91.62% 相对单模型 +0.26pp 不显著（p=0.291），报告口径中只当探索性结果。
- 本仓库中 `report/` 的 Word/PDF 仍是原始版本（对应 Stage A 之前的结果），不要在课程提交中当作最终版报告直接提交；最终报告与 PPT/录屏仍需另行更新。

## 7. 代码与复现

新增/修改的关键文件：

- `src/engine.py`：ParallelTrieEngine + 向量化 BoolQ；`src/trie.py`：`batch_log_probs_depth1`。
- `src/trainer.py`：KL anchor 修复、query-context KL cache、allbranch 4D 训练、micro-batch 梯度累积、curriculum 顺序采样。
- `src/metrics.py`：精确 McNemar + 配对 Bootstrap。
- `scripts/01_...`~`04_...`、`scripts/03_train_models.py`（显式 CLI / `train_sample_ids`）。
- Stage B/B2 相关脚本：`stage_b_train.py`、`stage_b_eval.py`、`stage_b2_prepare.py`、`stage_b2_train.py`、`stage_b2_unit_check.py`、`stage_b2_eval_and_analyze.py`、`stage_b2_attrib_train.py`、`stage_b2_attrib_eval.py`、`stage_b2_attrib_interaction.py` 等。

结果目录：

- `results/`：原始版本结果、图表、截图。
- `results/stage_a_reference/`：Stage A 本地参考预测与逐样本数组。
- `stage_b_results/`：Stage B1 `b_full_sft`、`b_kl_anchor3_4556` 的概率、指标与训练记录。
- `stage_b2_results/`：Stage B2 的 5 个模型的全量结果、`post_train_metrics`、显著性、顺序扰动、工具路由与校准；`stage_b2_results/attrib/` 是 2×2 归因的新增两格与完整归因汇总（`attribution_summary.json`、`attribution_interaction.json`）。
- `checkpoints/`：原有 7 个云端 LoRA 不变；新增 `b_full_sft`、`b_kl_anchor3_4556`、5 个 `b2_*` 及 2 个 `b2c_*` 检查点。

最快复核：

```bash
export JEV_MODEL_PATH=/path/to/Qwen3-0.6B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
python scripts/stage_b2_attrib_eval.py     # 2x2 新增两格 + 归因汇总
python scripts/stage_b2_eval_and_analyze.py # 重新做 B2 全量评测（较久）
python scripts/stage_b2_train.py --runs b2_full_allbranch_hardneg_kl_mlp  # 仅重训该模型
```
