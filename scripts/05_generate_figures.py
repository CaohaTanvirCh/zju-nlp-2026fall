"""Step 5: Generate 6 high-DPI publication-quality figures from real results/*.json."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURES_DIR, RESULTS_DIR


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    }
)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    base = json.loads((RESULTS_DIR / "baselines_metrics.json").read_text(encoding="utf-8"))
    post = json.loads((RESULTS_DIR / "post_train_metrics.json").read_text(encoding="utf-8"))
    bonus = json.loads((RESULTS_DIR / "bonus_and_robustness.json").read_text(encoding="utf-8"))
    cases = json.loads((RESULTS_DIR / "case_studies.json").read_text(encoding="utf-8"))

    # --- Figure 1: Latency Speedup (Online bs=1 & Batch bs=32) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    lat = base["latency_benchmark_ms_per_sample"]

    ax = axes[0]
    m1 = ["Generative AR\n(bs=1, uncached)", "Uncached Trie\n(bs=1)", "Cached Trie\n(bs=1)"]
    v1 = [lat["bs1_generative_ar"], lat["bs1_uncached_trie"], lat["bs1_cached_trie"]]
    c1 = ["#8c8c8c", "#d95f02", "#1b9e77"]
    bars1 = ax.bar(m1, v1, color=c1, width=0.55)
    ax.set_ylabel("Latency (ms / sample)")
    ax.set_title("Online Single-Query Inference Latency (bs=1)")
    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + max(v1) * 0.02, f"{h:.1f} ms", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(v1) * 1.18)

    ax = axes[1]
    sft_gen_lat = post["sft_generative_ar"]["latency_batch32_ms"]
    sft_trie_lat = next(r["latency_batch32_ms"] for r in post["post_train_rows"] if r["ckpt"] == "sft")
    m2 = ["Base Gen AR\n(bs=32)", "SFT Gen AR\n(bs=32)", "Base Cached Trie\n(bs=32)", "SFT Cached Trie\n(bs=32)"]
    v2 = [lat["bs32_generative_ar"], sft_gen_lat, lat["bs32_cached_trie"], sft_trie_lat]
    c2 = ["#8c8c8c", "#7570b3", "#66c2a5", "#1b9e77"]
    bars2 = ax.bar(m2, v2, color=c2, width=0.55)
    ax.set_ylabel("Throughput Latency (ms / sample)")
    ax.set_title("Batched Inference Throughput (3,080 Test Queries, bs=32)")
    for b in bars2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + max(v2) * 0.02, f"{h:.2f} ms", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(v2) * 1.18)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_trie_and_kvcache_speedup.png", dpi=300)
    plt.close()

    # --- Figure 2: Main Comparison on BANKING77 (3,080 Test Samples) ---
    selected_methods = [
        ("Base-Gen (AR)", base["baseline_rows"][0]["accuracy"], base["baseline_rows"][0]["macro_f1"]),
        ("Base-Trie", base["baseline_rows"][1]["accuracy"], base["baseline_rows"][1]["macro_f1"]),
        ("AnyJev\n(Cyc4+Prior)", base["baseline_rows"][4]["accuracy"], base["baseline_rows"][4]["macro_f1"]),
        ("SFT-LoRA\n(Gen AR)", post["sft_generative_ar"]["accuracy"], post["sft_generative_ar"]["macro_f1"]),
        ("SFT-LoRA\n(Trie Eval)", *[
            (r["accuracy"], r["macro_f1"]) for r in post["post_train_rows"] if r["ckpt"] == "sft"
        ][0]),
        ("Tree-Listwise\n(beta=0)", *[
            (r["accuracy"], r["macro_f1"]) for r in post["post_train_rows"] if r["ckpt"] == "listwise_beta0"
        ][0]),
        ("Tree+KL\n(beta=0.05)", *[
            (r["accuracy"], r["macro_f1"]) for r in post["post_train_rows"] if r["ckpt"] == "listwise_kl_005"
        ][0]),
        ("Tree+HardNeg\n+KL", *[
            (r["accuracy"], r["macro_f1"]) for r in post["post_train_rows"] if r["ckpt"] == "listwise_hard_neg"
        ][0]),
    ]
    labels_m = [x[0] for x in selected_methods]
    accs = [x[1] * 100 for x in selected_methods]
    f1s = [x[2] * 100 for x in selected_methods]

    x = np.arange(len(labels_m))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro-F1 (%)", color="#e07b39")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_m, fontsize=8.8)
    ax.set_ylabel("Score (%)")
    ax.set_title("BANKING77 (77-Class, n=3,080) Performance: Zero-Shot vs SFT vs Tree-Listwise")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_main_comparison_banking77.png", dpi=300)
    plt.close()

    # --- Figure 3: Reliability Diagrams & ECE Reduction ---
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))
    r_base = base["baseline_rows"][1]
    r_sft = next(r for r in post["post_train_rows"] if r["ckpt"] == "sft")
    r_hn = next(r for r in post["post_train_rows"] if r["ckpt"] == "listwise_hard_neg")

    panels = [
        ("Base-Trie (Zero-Shot)", r_base["ece_bins"], r_base["ece"], base["baseline_rows"][2]["ece_bins"], base["baseline_rows"][2]["ece"]),
        ("SFT-LoRA (Trie Eval)", r_sft["ece_bins"], r_sft["ece"], r_sft["ece_bins_after_temp"], r_sft["ece_after_temp"]),
        ("Tree+HardNeg+KL", r_hn["ece_bins"], r_hn["ece"], r_hn["ece_bins_after_temp"], r_hn["ece_after_temp"]),
    ]
    for ax, (title, bins_raw, ece_raw, bins_cal, ece_cal) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect Calibration")
        valid_raw = [b for b in bins_raw if b["count"] > 0]
        ax.plot(
            [b["avg_conf"] for b in valid_raw],
            [b["avg_acc"] for b in valid_raw],
            marker="o",
            color="#d95f02",
            linewidth=1.8,
            label=f"Uncalibrated (ECE={ece_raw:.4f})",
        )
        if bins_cal is not None:
            valid_cal = [b for b in bins_cal if b["count"] > 0]
            ax.plot(
                [b["avg_conf"] for b in valid_cal],
                [b["avg_acc"] for b in valid_cal],
                marker="s",
                color="#1b9e77",
                linewidth=1.8,
                label=f"Temp Scaled (ECE={ece_cal:.4f})",
            )
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8.2, loc="upper left")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_reliability_diagrams_ece.png", dpi=300)
    plt.close()

    # --- Figure 4: KL Regularization Pareto (BANKING77 Acc vs General PPL & BoolQ Transfer) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    kl_points = [
        ("Base", base["baseline_rows"][1]["accuracy"] * 100, base["base_general_ppl"], base["base_boolq_acc"] * 100),
        ("SFT", r_sft["accuracy"] * 100, r_sft["general_ppl"], r_sft["boolq_acc"] * 100),
    ]
    for ckpt, lbl in [
        ("listwise_beta0", "Tree (b=0)"),
        ("listwise_kl_005", "Tree (b=0.05)"),
        ("listwise_kl_020", "Tree (b=0.20)"),
    ]:
        rr = next(r for r in post["post_train_rows"] if r["ckpt"] == ckpt)
        kl_points.append((lbl, rr["accuracy"] * 100, rr["general_ppl"], rr["boolq_acc"] * 100))

    ax = axes[0]
    offset_map = {
        "Base": (-36, 8),
        "SFT": (-4, -15),
        "Tree (b=0)": (10, -4),
        "Tree (b=0.05)": (-28, -16),
        "Tree (b=0.20)": (10, 7),
    }
    for lbl, acc_v, ppl_v, _ in kl_points:
        col = "#7570b3" if lbl == "Base" else ("#d95f02" if lbl == "SFT" else "#1b9e77")
        ax.scatter(ppl_v, acc_v, s=95, color=col, zorder=3)
        ox, oy = offset_map.get(lbl, (5, 4))
        ax.annotate(lbl, (ppl_v, acc_v), textcoords="offset points", xytext=(ox, oy), fontsize=8.6)
    ax.set_xlim(54.8, 59.8)
    ax.set_ylim(14, 89)
    ax.set_xlabel("General Language Perplexity (Lower = Less Forgetting)")
    ax.set_ylabel("BANKING77 Test Accuracy (%)")
    ax.set_title("Trade-off: Intent Accuracy vs. General Language Retention")

    ax = axes[1]
    names_p = [x[0] for x in kl_points]
    bq_accs = [x[3] for x in kl_points]
    cols_p = ["#7570b3", "#d95f02", "#66c2a5", "#238b45", "#005824"]
    bars_bq = ax.bar(names_p, bq_accs, color=cols_p, width=0.52)
    ax.set_ylabel("BoolQ Accuracy (%)")
    ax.set_title("Cross-Task Transfer on BoolQ (Zero-Shot, n=500)")
    ax.set_ylim(0, max(bq_accs) * 1.18)
    ax.tick_params(axis="x", labelsize=8.8)
    for b in bars_bq:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_kl_pareto_and_boolq.png", dpi=300)
    plt.close()

    # --- Figure 5: Confusable Classes F1 & Hard-Negative Heatmap ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    r_rand = next(r for r in post["post_train_rows"] if r["ckpt"] == "listwise_random_neg")
    r_kl05 = next(r for r in post["post_train_rows"] if r["ckpt"] == "listwise_kl_005")

    ax = axes[0]
    m_cf = ["Base-Trie", "SFT-LoRA", "Tree+KL\n(Full)", "Tree+\nRandNeg+KL", "Tree+\nHardNeg+KL"]
    v_cf = [
        r_base["confusable_f1"] * 100,
        r_sft["confusable_f1"] * 100,
        r_kl05["confusable_f1"] * 100,
        r_rand["confusable_f1"] * 100,
        r_hn["confusable_f1"] * 100,
    ]
    bars_cf = ax.bar(m_cf, v_cf, color=["#8c8c8c", "#d95f02", "#2b5c8f", "#7570b3", "#1b9e77"], width=0.52)
    ax.set_ylabel("Top-20 Confusable Classes Macro-F1 (%)")
    ax.set_title("Hard-Negative Mining on Top-20 Confusable Intents")
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_ylim(0, 105)
    for b in bars_cf:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8)

    ax = axes[1]
    cm_hn = np.asarray(cases["cm12_hardneg"], dtype=float)
    row_sums = np.maximum(cm_hn.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_hn / row_sums
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    short_lbls = [l[:16] + ".." if len(l) > 18 else l for l in cases["top12_confusable_labels"]]
    ax.set_xticks(range(len(short_lbls)))
    ax.set_yticks(range(len(short_lbls)))
    ax.set_xticklabels(short_lbls, rotation=45, ha="right", fontsize=7.2)
    ax.set_yticklabels(short_lbls, fontsize=7.2)
    ax.set_title("Confusion Matrix (Top-12 Confusable Intents)", fontsize=10.8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_confusion_matrix_and_hardneg.png", dpi=300)
    plt.close()

    # --- Figure 6: Order Perturbation Robustness & Agent Tool Routing Risk-Coverage ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax = axes[0]
    ord_rows = bonus["order_perturbation"]
    ord_names = ["Base-Trie", "Tree+KL\n(Fixed Order)", "Tree+OrderPerturb\n+KL"]
    ord_means = [r["mean_acc"] * 100 for r in ord_rows]
    ord_stds = [r["std_acc"] * 100 for r in ord_rows]
    ord_flips = [r["mean_flip_rate"] * 100 for r in ord_rows]
    x_o = np.arange(len(ord_names))
    b_acc = ax.bar(x_o - 0.18, ord_means, 0.34, yerr=ord_stds, capsize=4, label="Mean Acc (%)", color="#2b5c8f")
    b_flp = ax.bar(x_o + 0.18, ord_flips, 0.34, label="Prediction Flip Rate (%)", color="#d95f02")
    ax.set_xticks(x_o)
    ax.set_xticklabels(ord_names, fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Category Order Perturbation Robustness (4 Permutations)")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8.5)
    for b, err_v in zip(b_acc, ord_stds):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + err_v + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    for b in b_flp:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax = axes[1]
    rc = bonus["agent_tool_routing"]
    for key, label, col, ls in [
        ("risk_coverage_base", "Base-Trie Tool Router", "#8c8c8c", "--"),
        ("risk_coverage_hardneg_uncal", "Tree+HardNeg (Uncalibrated)", "#d95f02", "-."),
        ("risk_coverage_hardneg_cal", "Tree+HardNeg (Temp Scaled)", "#1b9e77", "-"),
    ]:
        pts = rc[key]
        covs = [p["coverage"] * 100 for p in pts if p["coverage"] > 0.02]
        saccs = [p["selective_acc"] * 100 for p in pts if p["coverage"] > 0.02]
        ax.plot(covs, saccs, marker="o", markersize=4, linestyle=ls, color=col, linewidth=1.8, label=label)
    ax.set_xlabel("Coverage (% of Queries Auto-Routed by System 1)")
    ax.set_ylabel("Selective Tool Routing Accuracy (%)")
    ax.set_title("BONUS: Selective Agent Tool Routing (12 Banking APIs)")
    ax.legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_order_robustness_and_agent_routing.png", dpi=300)
    plt.close()
    print("Generated all 6 figures in results/figures/.")


if __name__ == "__main__":
    main()
