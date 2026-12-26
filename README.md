# 选题三：基于大语言模型的结构化决策与后训练优化（Qwen3-0.6B + BANKING77）

本仓库基于 **`Qwen/Qwen3-0.6B`** 和 BANKING77（77 类、官方 3,080 测试集）实现结构化概率决策与 LoRA 后训练。原始版本最高 **83.77%**；经 Stage A/B1/B2 后，最佳单模型达到 **91.36%**。

> **最新实验汇总以 [`IMPROVEMENTS.md`](IMPROVEMENTS.md) 为准。** `report/` 下的 Word/PDF 是旧的原始版本报告（对应 83.77%），尚未重写到最新结果；不要把它当成最终版直接提交。新的总报告、PPT 与录屏仍需完成。

## 最新结果（BANKING77 Test，n=3,080）

| 版本 | Test Acc | Macro-F1 | PPL | BoolQ |
| :--- | ---: | ---: | ---: | ---: |
| 原始最佳 `Tree + RandomNeg + KL` | 83.77% | 0.8373 | 56.16 | 58.4% |
| Stage B1 `b_full_sft`（9,003 条，2ep） | 88.38% | 0.8837 | 59.43 | 38.4% |
| **Stage B2 主模型 `b2_full_allbranch_hardneg_kl_mlp`** | **91.36%** | **0.9137** | 79.75 | 66.6% |

- 相对原始最佳：**+7.59pp**（McNemar `p=9.82e-40`，错误数下降约 46.8%）；相对原版 SFT 82.86%：+8.50pp。
- 主模型 = 全量 9,003 训练 + 3 epochs + attention+MLP LoRA + 全分支 HardNeg + Query-Context KL β=0.10；单模型为主，双模型集成 91.62% 仅探索性（相对主模型 +0.26pp，`p=0.291`）。
- 2×2 归因：MLP 容量与 epochs 都有独立正作用，但显著次可加（交互 −1.42pp，95% CI [−2.56,−0.29]）。91.36% 不属于某一个单因素。
- 代价：主模型 PPL 79.75 明显退化（原版 SFT 55.34）；BoolQ 66.6%。不要把 91.36% 写成整体能力提升。
- 其余消融、显著性、Prompt 对齐、顺序扰动和 Agent 路由见 `IMPROVEMENTS.md` 与 `stage_b2_results/`。

## 目录

```text
.
├── README.md
├── IMPROVEMENTS.md                    # Stage A/B1/B2 + 2x2 归因的合并总报告
├── src/                               # 最新实现（含 ParallelTrieEngine/全分支训练/统计检验）
├── scripts/                           # 原 01~06 + Stage B/B2/归因脚本
├── checkpoints/                       # 原 7 个云端 LoRA + 新 Stage B1/B2/归因 LoRA
├── results/                           # 原始云端结果/图/截图 + stage_a_reference 本地参考
├── stage_b_results/                   # Stage B1 结果与预测
├── stage_b2_results/                  # Stage B2 全量结果与 stage_b2_results/attrib 2x2 结果
├── data_cache/                        # BANKING77 切分、BoolQ-500 缓存
├── report/                            # 原始版本报告（旧，需更新）
├── requirements.txt
└── run_cloud_all.sh
```

- `checkpoints/` 中新加的目录：`b_full_sft`、`b_kl_anchor3_4556`、`b2_allbranch_hardneg_4556`、`b2_full_tree_kl`、`b2_full_allbranch_hardneg_kl`、`b2_full_allbranch_hardneg_kl_mlp`、`b2_order_curriculum_kl`、`b2c_attn3`、`b2c_mlp2`。
- 本地评测需要把 `JEV_MODEL_PATH` 指到 Hugging Face 格式的 Qwen3-0.6B 目录；模型权重本身不在仓库内。

## 快速复核

```bash
export JEV_MODEL_PATH=/path/to/Qwen3-0.6B
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Stage B2 2x2 归因：重新评测新增两格并生成归因汇总
python scripts/stage_b2_attrib_eval.py
python scripts/stage_b2_attrib_interaction.py

# 重训主模型（9003 条、3 epochs、MLP LoRA、allbranch HardNeg、KL 0.10）
python scripts/stage_b2_train.py --runs b2_full_allbranch_hardneg_kl_mlp

# 产生全部 B2 评测/显著性/顺序扰动/Agent 路由（较久）
python scripts/stage_b2_eval_and_analyze.py
```

训练脚本使用 `micro_batch_size=8 × grad_accum=2` 的显存安全实现（在 RTX 4060 Laptop 8GB 上可运行）；涉及 `results`/`stage_b2_results` 的脚本以仓库根为工作目录。旧的 7 个 LoRA 的加载方式保持不变：先加载基座模型，再用 `PeftModel.from_pretrained(base_model, "checkpoints/<name>")`。

## 关键局限

- 主模型 PPL 79.75；本结果以 BANKING77 域内 Acc/F1 为主，不能把通用语言和跨任务能力视为同步提升。
- 单 seed=42，没有多 seed 方差；测试集已在多阶段多次使用，后续比较属探索性。
- 2×2 没有单独拆解 allbranch / HardNeg / Query-Context KL 相对于 SFT 的贡献；这些在四个单元中相同。
- 原始 `report/` 里的 83.77% 内容与 5 人占位信息未更新；正式提交前需重写报告、补真实贡献占比并完成 PPT/录屏。
