# 选题三：基于大语言模型的结构化决策与后训练优化（Qwen3-0.6B + BANKING77）

本目录基于 **`Qwen/Qwen3-0.6B`** 与官方 **`BANKING77`**（77 类意图，3,080 条测试集）及 **`BoolQ`**（500 条迁移集），在华为云 ModelArts（`1 * ascend-snt9b1` NPU / PyTorch 2.6.0 / CANN 8.2.rc1）上完整实现了选题三的全部必做任务、三项进阶探索及 Agent 工具路由 BONUS，并已生成完整的课程大作业报告（`.md` / `.docx` / `.pdf` / 纯文字 `.txt`）。

## 目录结构

```text
topic3_jev/
├── README.md
├── run_cloud_all.sh                   # 云端一键环境修复、模型拉取与 01~04 全流程执行脚本
├── src/
│   ├── config.py                      # 模型路径、LoRA 与超参数配置
│   ├── device_utils.py                # CUDA / Ascend NPU / MPS / CPU 自动适配
│   ├── data.py                        # BANKING77(9003/1000/3080)、BoolQ、PPL 探针与 12 类工具映射
│   ├── trie.py                        # Qwen3 分词器下的 CandidateTrie 前缀树与树分解损失
│   ├── kv_cache_utils.py              # Shared-Prefix KV-Cache 与跨版本 DynamicCache.crop() 适配
│   ├── engine.py                      # Generative AR、Uncached/Cached Trie 与 AnyJev 消偏推理引擎
│   ├── trainer.py                     # LoRA 后训练（SFT、Tree-Listwise、KL、HardNeg/RandNeg、OrderPerturb）
│   └── metrics.py                     # Accuracy、Macro-F1、Confusable-F1、ECE、TempScaling、Risk-Coverage
├── scripts/
│   ├── 01_setup_and_verify.py         # 环境探针、Trie 归一性与 Cached/Uncached 等价性验证
│   ├── 02_eval_baselines.py           # Zero-Shot 生成式 vs Trie vs AnyJev 与延迟基准评测
│   ├── 03_train_models.py             # 7 组 LoRA 后训练变体训练脚本
│   ├── 04_eval_all_and_bonus.py       # 3,080 全量评测、校准、BoolQ、顺序扰动与 Agent 路由 BONUS
│   ├── 05_generate_figures.py         # 生成 6 张 300 DPI 实验分析图
│   └── 06_build_reports.py            # 编译 Word (.docx)、PDF (.pdf) 与纯文字查重版 (.txt)
├── checkpoints/                       # 7 组华为云实训 LoRA 权重（adapter_config.json + adapter_model.safetensors + train_history.json）
├── topic3_cloud_results.tar.gz        # 华为云原始结果压缩包（results + train_history + cloud_run.log）
├── results/
│   ├── *.json                         # 华为云实测全部指标、日志与 Case Study
│   ├── figures/                       # 6 张 300 DPI 实验图表
│   └── screenshots/                   # 华为云 JupyterLab 运行完成截图与控制台停机截图
└── report/
    ├── 大作业报告_选题三.md
    ├── 大作业报告_选题三.docx
    ├── 大作业报告_选题三.pdf
    └── 大作业报告_选题三_纯文字查重版.txt
```

## 核心实验结果速览（BANKING77 全量 3,080 测试集）

- **Zero-Shot 结构化优势**：`Base-Generative (AR)` 14.09% → `Base-Trie` 18.80% → `Base-AnyJev (Prior α=0.8)` **19.81%**；验证集温度缩放（$T^*=3.16$）将 Base-Trie ECE 从 `0.3877` 降至 **`0.0493`**。
- **SFT vs Tree-Listwise 推理增益**：同组 `SFT-LoRA` 权重在 Generative AR 下为 `74.16%`，改用 `CandidateTrie` 评测跃升至 **`82.86%`**（+8.70%）。
- **后训练优化**：`Tree-Listwise + KL (β=0.05)` 达 **`83.15%`**（通用语料 PPL `57.51` 最接近基座 `59.10`）；`Tree + RandomNeg + KL` 达全场最高 **`83.77%`**（Macro-F1 **`0.8373`**，ECE **`0.0154`**）；`Tree + HardNeg + KL` 在跨任务 `BoolQ` 零样本迁移上达最高 **`67.00%`**（+10.2%）。
- **鲁棒性与 Agent 路由 BONUS**：`OrderPerturb` 将 4 组候选重排的预测翻转率从 `47.53%` 降至 **`35.87%`**；在 12 类客服 API 工具路由中，置信度门控 $\tau=0.90$ 时覆盖 **`69.09%`** 请求且准确率达 **`98.68%`**。

## 实验图表预览

![BANKING77 全量主实验对比](results/figures/fig2_main_comparison_banking77.png)

![候选顺序扰动鲁棒性与 Agent 工具路由](results/figures/fig6_order_robustness_and_agent_routing.png)

## 环境安装与复现命令

```bash
# 1. 安装核心依赖
pip install -r requirements.txt

# 2. 云端一键环境准备、模型拉取与 01~04 全流程训练评测（CUDA / Ascend NPU）
bash run_cloud_all.sh

# 3. 本地基于 results/ 重新生成 300 DPI 图表与多格式大作业报告
python scripts/05_generate_figures.py && python scripts/06_build_reports.py
```

## 加载 7 组 LoRA 权重说明

`checkpoints/` 下完整保留了 7 组华为云原始 LoRA 产物（`sft`、`listwise_beta0`、`listwise_kl_005`、`listwise_kl_020`、`listwise_random_neg`、`listwise_hard_neg`、`listwise_order_perturb`，每组 `adapter_model.safetensors` 为 `17.53 MiB`、`4,587,520` 参数）。因 `adapter_config.json` 原样保留了云端 ModelScope 缓存路径字段，推荐按如下方式先加载基座 `Qwen/Qwen3-0.6B` 再挂载任意一组 LoRA：

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype="auto")
model = PeftModel.from_pretrained(base_model, "checkpoints/listwise_random_neg")
```
