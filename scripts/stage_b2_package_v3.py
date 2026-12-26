"""Package verified Stage B2 deliverables cleanly into submit/v3_stage_b2_allbranch_listwise_verified/."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

WORK = Path("/home/chilia/nlp/code/test/stage_b2_work")
SUBMIT = Path("/home/chilia/nlp/code/test/submit/v3_stage_b2_allbranch_listwise_verified")
B2_CKPTS = [
    "b2_allbranch_hardneg_4556",
    "b2_full_tree_kl",
    "b2_full_allbranch_hardneg_kl",
    "b2_full_allbranch_hardneg_kl_mlp",
    "b2_order_curriculum_kl",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    summary_path = WORK / "stage_b2_results" / "stage_b2_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    if SUBMIT.exists():
        shutil.rmtree(SUBMIT)
    SUBMIT.mkdir(parents=True, exist_ok=True)

    # Clean code directories (no __pycache__ / *.pyc)
    for folder in ("src", "scripts"):
        shutil.copytree(
            WORK / folder,
            SUBMIT / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for fname in ("run_cloud_all.sh", "requirements.txt", "README.md", "STAGE_B2_REPORT.md"):
        src_f = WORK / fname
        if src_f.exists():
            shutil.copy2(src_f, SUBMIT / fname)

    # Only Stage B2 checkpoints (do NOT duplicate Stage A 7 checkpoints or B1 checkpoints or base model)
    ckpt_dst = SUBMIT / "checkpoints"
    ckpt_dst.mkdir(parents=True, exist_ok=True)
    for ck in B2_CKPTS:
        src_c = WORK / "checkpoints" / ck
        if src_c.exists():
            shutil.copytree(src_c, ckpt_dst / ck, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # Copy stage_b2_results excluding giant KL cache .pt files (can be rebuilt in ~30s)
    res_dst = SUBMIT / "stage_b2_results"
    res_dst.mkdir(parents=True, exist_ok=True)
    for p in (WORK / "stage_b2_results").iterdir():
        if p.is_file() and not p.name.endswith(".pt"):
            shutil.copy2(p, res_dst / p.name)

    # Copy compact reference JSONs only (NO duplicate 13.5 MiB post_train_predictions.npz!)
    ref_dst = SUBMIT / "reference_metrics"
    ref_dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "results/baselines_metrics.json",
        "results/post_train_metrics.json",
        "results/significance_tests.json",
        "stage_b_results/stage_b_primary_results.json",
        "stage_b_results/stage_b_extra_metrics.json",
        "stage_b_results/hard_neg_map_sft.json",
    ):
        src_f = WORK / fname
        if src_f.exists():
            shutil.copy2(src_f, ref_dst / src_f.name)

    b1 = summary["b1_full_sft_ref"]
    champ = summary["best_b2_single"]
    champ_row = next(r for r in summary["b2_metrics"] if r["ckpt"] == champ)
    improvements = [
        "# Stage B2 Improvements (`v3_stage_b2_allbranch_listwise_verified`)",
        "",
        "Base references: `git_src` commit `e2ff774` (unmodified), Stage A `v1` (`82.79%` SFT / `83.77%` RandomNeg), Stage B1 `v2` (`b_full_sft`: `88.38%` Acc, BoolQ collapsed to `38.4%` with `2.2%` True rate).",
        "",
        "## Key Changes",
        "1. **1-Pass All-Branch 4D Tree Mask Training (`src/trainer.py`)**: Exact differentiable `[B, 77]` log-probabilities in a single forward pass, fixing cross-bucket gradient blindness in legacy `sub_trie.path_loss`.",
        "2. **Precomputed Query-Context KL + `eval()` Prefix Refresh**: Anchors on 4 last real query tokens + 3 non-decision template tokens (excluding decision root `' ['`), caches frozen-base Top-256 + exact tail-bucket distributions on CPU (`kl_err = 0.003922 < 5e-3`), and fixes dropout-mask freezing on `compute_prefix_kv`.",
        "3. **Two-Stage Semantic HardNeg Mining**: Mined from SFT and Full-SFT validation distributions (only `4.44–4.55 / 15` overlap with legacy zero-shot bias map).",
        "4. **Curriculum OrderPerturb (`b2_order_curriculum_kl`)**: Canonical/cyclic/random permutation schedule + inline Query-Context KL.",
        "5. **VRAM-Safe Gradient Accumulation**: `micro_batch_size=8 x grad_accum=2` (effective `bs=16`, peak VRAM `<= 6.3 GiB` on RTX 4060 8GB, zero WDDM paging).",
        "6. **Clean Packaging**: Excludes `__pycache__`, `*.pyc`, duplicate `post_train_predictions.npz`, legacy checkpoints, and `.pt` KL caches.",
        "",
        f"## Headline Comparison (`n=3,080` BANKING77)",
        f"- **Stage B1 `b_full_sft`**: `{b1['accuracy']*100:.2f}%` Acc | `{b1['macro_f1']:.4f}` Macro-F1 | PPL `{b1['general_ppl']:.2f}` | BoolQ `{b1['boolq_acc']*100:.1f}%` (pred_1 `{b1['boolq_pred_1_rate']*100:.1f}%`)",
        f"- **Stage B2 `{champ}`**: **`{champ_row['accuracy']*100:.2f}%`** Acc | **`{champ_row['macro_f1']:.4f}`** Macro-F1 | PPL **`{champ_row['general_ppl']:.2f}`** | BoolQ **`{champ_row['boolq_acc']*100:.1f}%`** (pred_1 `{champ_row['boolq_pred_1_rate']*100:.1f}%`)",
        "",
        "See `STAGE_B2_REPORT.md` and `stage_b2_results/stage_b2_summary.json` for full ablations, order perturbation, 3-level prompt control, 12-API agent routing, and paired McNemar/Bootstrap tests.",
    ]
    (SUBMIT / "IMPROVEMENTS.md").write_text("\n".join(improvements) + "\n", encoding="utf-8")

    # Write SHA256SUMS
    sha_lines = []
    for f in sorted(SUBMIT.rglob("*")):
        if f.is_file() and f.name != "SHA256SUMS":
            rel = f.relative_to(SUBMIT).as_posix()
            sha_lines.append(f"{_sha256(f)}  ./{rel}")
    (SUBMIT / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    total_mb = sum(f.stat().st_size for f in SUBMIT.rglob("*") if f.is_file()) / (1024 * 1024)
    has_pyc = any(f.suffix == ".pyc" or "__pycache__" in f.parts for f in SUBMIT.rglob("*"))
    print(f"Packaged {SUBMIT} | files={len(sha_lines)+1} | size={total_mb:.2f} MiB | any_pycache_or_pyc={has_pyc}")
    out = subprocess.check_output(["git", "-C", "/home/chilia/nlp/code/git_src", "status", "-s"], text=True)
    print(f"git_src clean: {out.strip() == ''}")


if __name__ == "__main__":
    main()
