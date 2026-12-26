# Stage A Verification Summary: ParallelTrieEngine & All 7 Cloud LoRAs

- **Workspace**: `/home/chilia/nlp/code/test/stage_a_work` (copied from `git_src` commit `e2ff774`)
- **Local GPU**: NVIDIA GeForce RTX 4060 Laptop 8GB (WSL2, PyTorch 2.7.1+cu128, fp16, `eval_batch_size=16`)
- **Cloud Reference**: Huawei Cloud ModelArts `1 * ascend-snt9b1` NPU (PyTorch 2.6.0, fp16, `eval_batch_size=32`)

## 1. Equivalence Verification (`ParallelTrieEngine` vs `UncachedTrieEngine`)

| Check | Metric | Value |
| :--- | :--- | :--- |
| **FP32** (`Parallel bs=4` vs `Uncached bs=1`, n=8) | `max_abs_diff` | `8.76e-06` |
| **FP32** (`Parallel bs=4`) | `prob_sum_max_err` | `4.44e-16` |
| **FP32** (`Parallel bs=4` vs `Uncached bs=1`, n=8) | `top1_agreement` | `100.0%` |
| **FP16** (`Parallel bs=4` vs `Uncached bs=1`, n=16) | `max_abs_diff` | `0.008949` |
| **FP16** (`Parallel bs=4` vs `Cached bs=4`, n=16) | `max_abs_diff` | `0.011973` |
| **FP16** (`Parallel bs=4`) | `prob_sum_max_err` | `4.44e-16` |
| **FP16** (`Parallel bs=4` vs `Uncached bs=1`, n=16) | `top1_agreement` | `100.0%` |

## 2. Fair Latency Benchmark on RTX 4060 (ms / sample, lower is better)

| Setting | Generative AR | Uncached Trie | Cached Trie (Crop-8) | **Parallel Trie (1-Pass)** | Speedup vs AR | Speedup vs Cached |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Online `bs=1` | 208.04 | 235.95 | 234.31 | **30.62** | **6.79x** | **7.65x** |
| Batched `bs=16` | 31.24 | — | 39.18 | **6.54** | **4.78x** | **5.99x** |
| Prior `run_baseline` `bs=32` (WDDM paging) | 286.97 | — | 312.03 | — | — | **47.7x** vs old default |

## 3. Zero-Shot Baselines: Cloud NPU vs Local RTX 4060 (`n=3,080`)

| Method | Cloud Acc | Local Acc | ΔAcc (pp) | Cloud F1 | Local F1 | Cloud ECE | Local ECE | Local Lat (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base-Generative (AR)` | 14.09% | 14.09% | +0.00 | 0.1103 | 0.1113 | — | — | 31.24 |
| `Base-Trie (Zero-Shot)` | 18.80% | 18.73% | -0.07 | 0.1494 | 0.1480 | 0.3877 | 0.3884 | 6.54 |
| `Base-Trie + TempCalib` | 18.80% | 18.73% | -0.07 | 0.1494 | 0.1480 | 0.0493 | 0.0481 | 6.54 |
| `Base-AnyJev (Prior a=0.8)` | 19.81% | 19.87% | +0.06 | 0.1685 | 0.1683 | 0.3516 | 0.3509 | 6.54 |
| `Base-AnyJev (Cyclic-4 + Prior)` | 19.77% | 19.71% | -0.06 | 0.1541 | 0.1531 | 0.1689 | 0.1699 | 26.02 |

Base PPL: Cloud `59.098` vs Local `59.099`; Base BoolQ(500): Cloud `56.80%` vs Local `57.00%`.

## 4. All 7 Cloud LoRA Checkpoints Verified Locally (`n=3,080`)

| Model | Cloud Acc | Local Acc | ΔAcc (pp) | Cloud F1 | Local F1 | Local ECE (raw→cal) | Cloud PPL / Local PPL | Cloud BoolQ / Local BoolQ | Local Lat (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `SFT-LoRA (Generative AR)` | 74.16% | 73.99% | -0.17 | 0.7356 | 0.7345 | — | — | — | 34.69 |
| `SFT-LoRA (Trie Eval)` | 82.86% | 82.79% | -0.07 | 0.8285 | 0.8279 | 0.0313→0.0140 | 55.31 / 55.34 | 64.0% / 64.0% | 8.24 |
| `Tree-Listwise (beta=0)` | 82.82% | 82.82% | +0.00 | 0.8277 | 0.8278 | 0.0345→0.0170 | 55.41 / 55.39 | 63.6% / 63.8% | 8.23 |
| `Tree-Listwise + KL (beta=0.05)` | 83.15% | 83.21% | +0.06 | 0.8305 | 0.8311 | 0.0203→0.0217 | 57.51 / 57.52 | 60.4% / 60.2% | 8.49 |
| `Tree-Listwise + KL (beta=0.20)` | 82.95% | 82.92% | -0.03 | 0.8293 | 0.8289 | 0.0285→0.0233 | 55.42 / 55.45 | 61.4% / 61.2% | 8.44 |
| `Tree + RandomNeg + KL` | 83.77% | 83.77% | +0.00 | 0.8373 | 0.8373 | 0.0163→0.0165 | 56.15 / 56.16 | 58.4% / 58.4% | 8.44 |
| `Tree + HardNeg + KL` | 82.89% | 82.92% | +0.03 | 0.8279 | 0.8283 | 0.0166→0.0231 | 56.78 / 56.82 | 67.0% / 67.0% | 8.52 |
| `Tree + OrderPerturb + KL` | 64.22% | 64.25% | +0.03 | 0.6173 | 0.6178 | 0.0220→0.0274 | 56.08 / 56.04 | 40.0% / 40.0% | 8.47 |

## 5. Order Perturbation Robustness (500 Test × 4 Permutations)

| Model | Cloud Mean Acc | Local Mean Acc | Cloud Flip Rate | Local Flip Rate |
| :--- | ---: | ---: | ---: | ---: |
| `Base-Trie (Zero-Shot)` | 17.65% | 17.60% | 91.80% | 91.93% |
| `Tree-Listwise + KL (Fixed Order)` | 60.10% | 60.25% | 47.53% | 47.40% |
| `Tree + OrderPerturb + KL` | 64.70% | 64.55% | 35.87% | 36.07% |

## 6. Agent Tool Routing BONUS (12 APIs, `n=3,080`)

- Tool Accuracy (Cloud / Local): Base `32.63% / 32.76%`, SFT `90.19% / 90.26%`, HardNeg `89.87% / 89.84%`.

## 7. Paired Statistical Significance Tests (`n=3,080`, Local RTX 4060)

| Comparison (A vs B) | ΔAcc (A−B) | 95% Bootstrap CI (Acc) | ΔMacro-F1 | 95% Bootstrap CI (F1) | n10 / n01 | McNemar p | Sig (α=0.05) |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | :---: |
| `sft_trie vs sft_gen` | +8.80 pp | [+7.56, +10.06] | +0.0934 | [+0.0815, +0.1065] | 343 / 72 | `2.21e-43` | **YES** |
| `listwise_beta0 vs sft_trie` | +0.03 pp | [-0.91, +1.01] | -0.0001 | [-0.0097, +0.0098] | 115 / 114 | `1` | no |
| `listwise_kl_005 vs sft_trie` | +0.42 pp | [-0.42, +1.36] | +0.0032 | [-0.0055, +0.0125] | 108 / 95 | `0.3997` | no |
| `listwise_kl_005 vs listwise_beta0` | +0.39 pp | [-0.49, +1.27] | +0.0033 | [-0.0055, +0.0122] | 102 / 90 | `0.4274` | no |
| `listwise_random_neg vs sft_trie` | +0.97 pp | [+0.00, +2.01] | +0.0094 | [-0.0005, +0.0198] | 131 / 101 | `0.05668` | no |
| `listwise_random_neg vs listwise_kl_005` | +0.55 pp | [-0.42, +1.62] | +0.0061 | [-0.0036, +0.0164] | 127 / 110 | `0.2986` | no |
| `listwise_random_neg vs listwise_hard_neg` | +0.84 pp | [-0.13, +1.88] | +0.0090 | [-0.0006, +0.0197] | 126 / 100 | `0.0961` | no |
| `listwise_hard_neg vs sft_trie` | +0.13 pp | [-0.97, +1.20] | +0.0004 | [-0.0106, +0.0115] | 142 / 138 | `0.8578` | no |
| `listwise_order_perturb vs listwise_kl_005` | -18.96 pp | [-20.59, -17.40] | -0.2133 | [-0.2293, -0.1996] | 65 / 649 | `4.789e-122` | **YES** |
