"""
Analysis 5: Semantic distance of LV mutations vs. effect size (Pass@1 drop).

For each applicable LV problem on HumanEval and LCB:
  - Compute normalized edit distance (difflib) between original and mutated prompt
  - Compute TF-IDF cosine distance as a semantic proxy
  - Compute effect size = mean Pass@1 drop across models

Hypothesis:
  HumanEval: flat / threshold-like effect (even tiny edit → large drop, retrieval-driven)
  LCB: monotone scaling (larger semantic change → larger drop, reasoning-driven)
"""

import json
import os
import re
import difflib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy import stats

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "inference_results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

# ── Model file lists ─────────────────────────────────────────────────────────

HE_ORIG_FILES = [
    "api/gpt-5-mini__HumanEval.json",
    "claude/claude-sonnet-4-20250514__HumanEval.json",
    "large_models/Qwen_Qwen2.5-Coder-32B-Instruct__HumanEval.json",
    "large_models/bigcode_starcoder2-15b-instruct-v0.1__HumanEval.json",
    "large_models/codellama_CodeLlama-34b-Instruct-hf__HumanEval.json",
    "large_models/deepseek-ai_deepseek-coder-33b-instruct__HumanEval.json",
    "large_models/mistralai_Codestral-22B-v0.1__HumanEval.json",
    "small_models/Qwen_Qwen2.5-Coder-7B-Instruct__HumanEval.json",
    "small_models/codellama_CodeLlama-7b-Instruct-hf__HumanEval.json",
    "small_models/deepseek-ai_deepseek-coder-6.7b-instruct__HumanEval.json",
]
HE_LV_FILES = [f.replace("__HumanEval.json", "__humanEval_lv_with_tests.json")
               for f in HE_ORIG_FILES]

LCB_ORIG_FILES = [
    "api/gpt-5-mini__livecodebench_public.json",
    "claude/claude-sonnet-4-20250514__livecodebench_public.json",
    "large_models/Qwen_Qwen2.5-Coder-32B-Instruct__livecodebench_public.json",
    "large_models/bigcode_starcoder2-15b-instruct-v0.1__livecodebench_public.json",
    "large_models/codellama_CodeLlama-34b-Instruct-hf__livecodebench_public.json",
    "large_models/deepseek-ai_deepseek-coder-33b-instruct__livecodebench_public.json",
    "large_models/mistralai_Codestral-22B-v0.1__livecodebench_public.json",
    "small_models/Qwen_Qwen2.5-Coder-7B-Instruct__livecodebench_public.json",
    "small_models/codellama_CodeLlama-7b-Instruct-hf__livecodebench_public.json",
    "small_models/deepseek-ai_deepseek-coder-6.7b-instruct__livecodebench_public.json",
]
LCB_LV_FILES = [
    "api/gpt-5-mini__livecodebench_LV_with_tests.json",
    "claude/claude-sonnet-4-20250514__livecodebench_LV_with_tests.json",
    "large_models/Qwen_Qwen2.5-Coder-32B-Instruct__livecodebench_LV_with_tests.json",
    "large_models/bigcode_starcoder2-15b-instruct-v0.1__livecodebench_LV_with_tests.json",
    "large_models/codellama_CodeLlama-34b-Instruct-hf__livecodebench_LV_with_tests.json",
    "large_models/deepseek-ai_deepseek-coder-33b-instruct__livecodebench_LV_with_tests.json",
    "large_models/mistralai_Codestral-22B-v0.1__livecodebench_LV_with_tests.json",
    "small_models/Qwen_Qwen2.5-Coder-7B-Instruct__livecodebench_LV_with_tests.json",
    "small_models/codellama_CodeLlama-7b-Instruct-hf__livecodebench_LV_with_tests.json",
    "small_models/deepseek-ai_deepseek-coder-6.7b-instruct__livecodebench_LV_with_tests.json",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_json(path):
    with open(path) as f:
        return json.load(f)


def extract_docstring(prompt: str) -> str:
    """Pull the triple-quoted docstring content; fall back to full prompt."""
    m = re.search(r'"""(.*?)"""', prompt, re.DOTALL)
    if m:
        return m[1].strip()
    m = re.search(r"'''(.*?)'''", prompt, re.DOTALL)
    return m[1].strip() if m else prompt.strip()


def normalized_edit_distance(a: str, b: str) -> float:
    """1 - SequenceMatcher ratio; 0 = identical, 1 = completely different."""
    return 1.0 - difflib.SequenceMatcher(None, a, b).ratio()


def tfidf_cosine_distance(texts_a, texts_b):
    """Batch TF-IDF cosine distance between paired texts. Returns array in [0,1]."""
    all_texts = texts_a + texts_b
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    tfidf = vec.fit_transform(all_texts)
    n = len(texts_a)
    sims = np.array([
        cosine_similarity(tfidf[i], tfidf[n + i])[0, 0]
        for i in range(n)
    ])
    return 1.0 - sims


# ── Data loading ──────────────────────────────────────────────────────────────

def load_pass_by_task(file_paths, task_id_field="task_id", pass_field="Pass@1"):
    """Load a dict: task_id -> Pass@1 (bool/int) for each file that exists."""
    result = {}  # file_path -> {task_id: pass}
    for rel in file_paths:
        path = RESULTS / rel
        if not path.exists():
            print(f"  MISSING: {rel}")
            continue
        data = load_json(path)
        result[rel] = {row[task_id_field]: bool(row[pass_field]) for row in data}
    return result


def load_lv_metadata(file_paths):
    """Load LV files: task_id -> {applicable, original_prompt, mutated_prompt}."""
    meta = {}
    for rel in file_paths:
        path = RESULTS / rel
        if not path.exists():
            continue
        data = load_json(path)
        for row in data:
            tid = row["task_id"]
            if tid not in meta and row.get("applicable", False):
                meta[tid] = {
                    "original_prompt": row["original_prompt"],
                    "mutated_prompt": row["mutated_prompt"],
                }
    return meta


def compute_per_problem_data(orig_files, lv_files, label):
    print(f"\n=== {label} ===")

    # Load original baselines: model -> {task_id: bool}
    orig_by_model = load_pass_by_task(orig_files)
    # Load LV results: model -> {task_id: bool}
    lv_by_model = load_pass_by_task(lv_files)
    # Load metadata (prompt pairs) from LV files
    meta = load_lv_metadata(lv_files)

    print(f"  Applicable LV problems with prompt pairs: {len(meta)}")
    print(f"  Models with orig results: {len(orig_by_model)}")
    print(f"  Models with LV results:   {len(lv_by_model)}")

    # For each applicable task, compute effect size across models
    records = []
    for tid, prompts in meta.items():
        orig_passes = []
        lv_passes = []
        for rel_o, rel_l in zip(orig_files, lv_files):
            o_map = orig_by_model.get(rel_o, {})
            l_map = lv_by_model.get(rel_l, {})
            if tid in o_map and tid in l_map:
                orig_passes.append(int(o_map[tid]))
                lv_passes.append(int(l_map[tid]))

        if len(orig_passes) < 3:
            continue  # need at least a few models

        orig_rate = np.mean(orig_passes)
        lv_rate = np.mean(lv_passes)
        effect = orig_rate - lv_rate  # positive = drop, negative = improvement

        records.append({
            "task_id": tid,
            "orig_pass_rate": orig_rate,
            "lv_pass_rate": lv_rate,
            "effect": effect,
            "n_models": len(orig_passes),
            "original_prompt": prompts["original_prompt"],
            "mutated_prompt": prompts["mutated_prompt"],
        })

    print(f"  Problems with ≥3 model results: {len(records)}")
    return records


# ── Distance computation ──────────────────────────────────────────────────────

def add_distances(records, use_docstring=True):
    """Add edit_dist and tfidf_dist fields to each record."""
    orig_texts = []
    mut_texts = []
    for r in records:
        if use_docstring:
            o = extract_docstring(r["original_prompt"])
            m = extract_docstring(r["mutated_prompt"])
        else:
            o = r["original_prompt"].strip()
            m = r["mutated_prompt"].strip()
        orig_texts.append(o)
        mut_texts.append(m)

    # Normalized edit distance
    for i, r in enumerate(records):
        r["edit_dist"] = normalized_edit_distance(orig_texts[i], mut_texts[i])

    # TF-IDF cosine distance (batch)
    tfidf_dists = tfidf_cosine_distance(orig_texts, mut_texts)
    for i, r in enumerate(records):
        r["tfidf_dist"] = float(tfidf_dists[i])

    return records


# ── Plotting ─────────────────────────────────────────────────────────────────

COLORS = {
    "HumanEval": "#2166ac",
    "LCB": "#d6604d",
}

def plot_distance_vs_effect(he_records, lcb_records, out_path):
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

    datasets = [("HumanEval", he_records), ("LCB", lcb_records)]
    dist_keys = [
        ("edit_dist",  "Normalized Edit Distance\n(1 − SequenceMatcher ratio)"),
        ("tfidf_dist", "TF-IDF Cosine Distance\n(char 3–5-gram, 1 − cosine)"),
    ]

    for row, (dist_key, xlabel) in enumerate(dist_keys):
        for col, (label, records) in enumerate(datasets):
            ax = fig.add_subplot(gs[row, col])
            color = COLORS[label]

            x = np.array([r[dist_key] for r in records])
            y = np.array([r["effect"] for r in records])

            # Scatter
            ax.scatter(x, y, alpha=0.45, s=22, color=color, linewidths=0,
                       label=f"n={len(records)}")

            # Trend line (lowess-like: use scipy linregress for simplicity)
            slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
            x_line = np.linspace(x.min(), x.max(), 200)
            ax.plot(x_line, intercept + slope * x_line, color="black",
                    linewidth=1.5, linestyle="--", alpha=0.8)

            # Spearman rho
            rho, p_spear = stats.spearmanr(x, y)

            # Annotate
            stat_text = (f"Pearson r={r_val:.2f} (p={p_val:.3f})\n"
                         f"Spearman ρ={rho:.2f} (p={p_spear:.3f})")
            ax.text(0.03, 0.97, stat_text, transform=ax.transAxes,
                    va="top", ha="left", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

            ax.axhline(0, color="gray", linewidth=0.7, linestyle=":")
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_ylabel("Effect Size\n(Orig − LV Pass@1 rate)", fontsize=9)
            ax.set_title(f"{label}", fontsize=11, fontweight="bold", color=color)
            ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "LV Mutation: Semantic Distance vs. Effect Size\n"
        "(each point = one problem, effect averaged over all models)",
        fontsize=12, fontweight="bold", y=0.98
    )

    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out_path}")
    plt.close()


def plot_distance_vs_effect_combined(he_records, lcb_records, out_path):
    """
    2×2 figure:
      Top row: scatter + OLS trend (all applicable problems)
      Bottom row: binned mean±SEM (solvable problems only, orig_pass_rate > 0)
    """
    fig = plt.figure(figsize=(13, 10))
    gs = gridspec.GridSpec(2, 2, hspace=0.50, wspace=0.38)

    datasets = [("HumanEval", he_records), ("LCB", lcb_records)]

    for col, (label, records) in enumerate(datasets):
        color = COLORS[label]
        x_all = np.array([r["edit_dist"] for r in records])
        y_all = np.array([r["effect"] for r in records])

        # ── top: scatter (all) ────────────────────────────────────────────────
        ax_top = fig.add_subplot(gs[0, col])

        ax_top.scatter(x_all, y_all, alpha=0.40, s=22, color=color, linewidths=0)

        slope, intercept, r_val, p_val, _ = stats.linregress(x_all, y_all)
        x_line = np.linspace(x_all.min(), x_all.max(), 200)
        ax_top.plot(x_line, intercept + slope * x_line, color="black",
                    linewidth=1.8, linestyle="--")

        rho, p_spear = stats.spearmanr(x_all, y_all)
        stat_text = (f"Pearson r = {r_val:.2f} (p = {p_val:.3f})\n"
                     f"Spearman ρ = {rho:.2f} (p = {p_spear:.3f})\n"
                     f"n = {len(records)}")
        ax_top.text(0.03, 0.97, stat_text, transform=ax_top.transAxes,
                    va="top", ha="left", fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.85))

        ax_top.axhline(0, color="gray", linewidth=0.8, linestyle=":")
        ax_top.set_xlabel("Normalized Edit Distance", fontsize=10)
        ax_top.set_ylabel("Effect Size (Δ Pass@1)", fontsize=10)
        ax_top.set_title(f"{label} — all applicable", fontsize=11,
                         fontweight="bold", color=color)

        # ── bottom: binned mean±SEM (solvable only) ───────────────────────────
        ax_bot = fig.add_subplot(gs[1, col])

        solvable = [r for r in records if r["orig_pass_rate"] > 0]
        x_s = np.array([r["edit_dist"] for r in solvable])
        y_s = np.array([r["effect"] for r in solvable])

        # Adaptive bins so each has enough samples
        n_bins = 6 if len(solvable) > 60 else 4
        bin_edges = np.percentile(x_s, np.linspace(0, 100, n_bins + 1))
        bin_edges = np.unique(bin_edges)
        bin_mids, bin_means, bin_sems, bin_ns = [], [], [], []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (x_s >= lo) & (x_s < hi)
            if mask.sum() < 2:
                continue
            ys = y_s[mask]
            bin_mids.append((lo + hi) / 2)
            bin_means.append(np.mean(ys))
            bin_sems.append(stats.sem(ys))
            bin_ns.append(mask.sum())

        bin_mids = np.array(bin_mids)
        bin_means = np.array(bin_means)
        bin_sems = np.array(bin_sems)

        ax_bot.bar(bin_mids, bin_means, width=(bin_edges[1] - bin_edges[0]) * 0.75,
                   color=color, alpha=0.65, yerr=bin_sems, capsize=4,
                   error_kw={"elinewidth": 1.2, "ecolor": "black"})
        ax_bot.axhline(0, color="gray", linewidth=0.8, linestyle=":")

        # Annotate n per bin
        for mid, n in zip(bin_mids, bin_ns):
            ax_bot.text(mid, ax_bot.get_ylim()[0] if bin_means.min() > -0.02 else
                        min(bin_means) - 0.01, f"n={n}",
                        ha="center", va="top", fontsize=7, color="gray")

        slope_s, intercept_s, r_s, p_s, _ = stats.linregress(x_s, y_s)
        rho_s, p_rho_s = stats.spearmanr(x_s, y_s)
        stat_s = (f"Pearson r = {r_s:.2f} (p = {p_s:.3f})\n"
                  f"Spearman ρ = {rho_s:.2f} (p = {p_rho_s:.3f})\n"
                  f"n = {len(solvable)} (solvable)")
        ax_bot.text(0.03, 0.97, stat_s, transform=ax_bot.transAxes,
                    va="top", ha="left", fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.85))

        ax_bot.set_xlabel("Normalized Edit Distance (binned, equal-frequency)", fontsize=10)
        ax_bot.set_ylabel("Mean Δ Pass@1 ± SEM", fontsize=10)
        ax_bot.set_title(f"{label} — solvable problems only", fontsize=11,
                         fontweight="bold", color=color)

    fig.suptitle(
        "LV Mutation: Semantic Distance vs. Effect on Pass@1\n"
        "(Normalized edit distance; each bar = equal-frequency bin)",
        fontsize=12, fontweight="bold"
    )
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close()


def print_summary(label, records):
    effects = [r["effect"] for r in records]
    edit_dists = [r["edit_dist"] for r in records]
    tfidf_dists = [r["tfidf_dist"] for r in records]
    print(f"\n{label} summary ({len(records)} problems)")
    print(f"  Effect size: mean={np.mean(effects):.3f}, std={np.std(effects):.3f}, "
          f"median={np.median(effects):.3f}")
    print(f"  Edit dist:   mean={np.mean(edit_dists):.3f}, std={np.std(edit_dists):.3f}, "
          f"range=[{min(edit_dists):.3f}, {max(edit_dists):.3f}]")
    print(f"  TF-IDF dist: mean={np.mean(tfidf_dists):.3f}, std={np.std(tfidf_dists):.3f}")

    for dist_key, dist_label in [("edit_dist", "Edit dist"), ("tfidf_dist", "TF-IDF dist")]:
        x = [r[dist_key] for r in records]
        y = effects
        r_val, p_val = stats.pearsonr(x, y)
        rho, p_rho = stats.spearmanr(x, y)
        print(f"  {dist_label} vs effect → Pearson r={r_val:.3f} (p={p_val:.4f}), "
              f"Spearman ρ={rho:.3f} (p={p_rho:.4f})")

    # Fraction of problems where orig_pass_rate > 0 (otherwise no possible drop)
    solvable = [r for r in records if r["orig_pass_rate"] > 0]
    print(f"  Problems originally solvable by ≥1 model: {len(solvable)}/{len(records)}")
    if solvable:
        eff_solv = [r["effect"] for r in solvable]
        print(f"    Effect among solvable: mean={np.mean(eff_solv):.3f}")


def save_records(records, path):
    out = [{k: v for k, v in r.items()
            if k not in ("original_prompt", "mutated_prompt")}
           for r in records]
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved records: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading HumanEval data...")
    he_records = compute_per_problem_data(HE_ORIG_FILES, HE_LV_FILES, "HumanEval")
    he_records = add_distances(he_records, use_docstring=True)

    print("\nLoading LCB data...")
    lcb_records = compute_per_problem_data(LCB_ORIG_FILES, LCB_LV_FILES, "LCB")
    lcb_records = add_distances(lcb_records, use_docstring=False)  # LCB has no docstring

    print_summary("HumanEval", he_records)
    print_summary("LCB", lcb_records)

    # Save records
    save_records(he_records, ROOT / "Data_analysis" / "semantic_dist_he_records.json")
    save_records(lcb_records, ROOT / "Data_analysis" / "semantic_dist_lcb_records.json")

    # 4-panel plot (both distance metrics × both datasets)
    plot_distance_vs_effect(
        he_records, lcb_records,
        FIGURES / "semantic_distance_vs_effect_4panel.png"
    )

    # Clean 2-panel plot (edit distance only)
    plot_distance_vs_effect_combined(
        he_records, lcb_records,
        FIGURES / "semantic_distance_vs_effect.png"
    )


if __name__ == "__main__":
    main()
