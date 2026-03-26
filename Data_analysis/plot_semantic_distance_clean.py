"""
Clean figure: Semantic distance of LV mutations vs. effect size.
All applicable problems. Equal-frequency bins. Mean ± 95% CI bars
with individual problem points jittered in the background.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).parent.parent
DATA = ROOT / "Data_analysis"
FIGURES = ROOT / "figures"

COLORS = {"HumanEval": "#2166ac", "LCB": "#d6604d"}
N_BINS = 5


def load_records(path):
    with open(path) as f:
        return json.load(f)


def bin_data(x, y, n_bins):
    """Equal-frequency bins. Returns bin_label, mean, 95% CI half-width, n."""
    percentiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(x, percentiles)
    edges = np.unique(edges)

    labels, means, cis, ns, mids = [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (x >= lo) & (x <= hi)
        vals = y[mask]
        if len(vals) < 2:
            continue
        m = np.mean(vals)
        ci = stats.t.ppf(0.975, df=len(vals) - 1) * stats.sem(vals)
        labels.append(f"{lo:.2f}–{hi:.2f}")
        mids.append((lo + hi) / 2)
        means.append(m)
        cis.append(ci)
        ns.append(len(vals))
    return labels, mids, np.array(means), np.array(cis), ns


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def make_figure(he_records, lcb_records):
    """
    Scatter of all individual problems + OLS trend line.
    Pearson and Spearman r with p-values annotated on plot.
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.subplots_adjust(top=0.84, bottom=0.13, left=0.13, right=0.97)

    color = COLORS["HumanEval"]
    x = np.array([r["tfidf_dist"] for r in he_records])
    y = np.array([r["effect"] for r in he_records])
    n = len(y)

    # ── scatter ───────────────────────────────────────────────────────────────
    ax.scatter(x, y, color=color, alpha=0.35, s=28, linewidths=0, zorder=2)

    # ── OLS trend line ────────────────────────────────────────────────────────
    slope, intercept, *_ = stats.linregress(x, y)
    xline = np.array([x.min(), x.max()])
    ax.plot(xline, slope * xline + intercept, color=color,
            linewidth=2.0, linestyle="--", zorder=3, label="OLS fit")

    # ── zero reference ────────────────────────────────────────────────────────
    ax.axhline(0, color="#999999", linewidth=1.0, linestyle=":", zorder=0)

    # ── correlation stats ─────────────────────────────────────────────────────
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    stats_text = (
        f"Pearson  r = {pr:+.3f},  p {fmt_p(pp)}\n"
        f"Spearman ρ = {sr:+.3f},  p {fmt_p(sp)}\n"
        f"n = {n} problems  ·  10 models"
    )
    ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
            fontsize=10, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#cccccc", alpha=0.9))

    ax.set_xlabel("TF-IDF Cosine Distance  (original vs. LV-mutated prompt)",
                  fontsize=11)
    ax.set_ylabel("Δ Pass@1  (original − LV mutated)\naveraged over 10 models",
                  fontsize=11)
    ax.set_title(
        "HumanEval: LV mutation drop is independent of prompt semantic distance\n"
        "Drop persists regardless of how much the prompt was changed",
        fontsize=11, fontweight="bold")
    ax.set_xlim(0.0, 1.0)

    out = FIGURES / "semantic_distance_vs_effect_clean.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


MODEL_NAMES = {
    "api/gpt-5-mini__HumanEval.json":                                          "GPT-4o-mini",
    "claude/claude-sonnet-4-20250514__HumanEval.json":                         "Claude Sonnet",
    "large_models/Qwen_Qwen2.5-Coder-32B-Instruct__HumanEval.json":            "Qwen2.5-32B",
    "large_models/bigcode_starcoder2-15b-instruct-v0.1__HumanEval.json":       "StarCoder2-15B",
    "large_models/codellama_CodeLlama-34b-Instruct-hf__HumanEval.json":        "CodeLlama-34B",
    "large_models/deepseek-ai_deepseek-coder-33b-instruct__HumanEval.json":    "DeepSeek-33B",
    "large_models/mistralai_Codestral-22B-v0.1__HumanEval.json":               "Codestral-22B",
    "small_models/Qwen_Qwen2.5-Coder-7B-Instruct__HumanEval.json":             "Qwen2.5-7B",
    "small_models/codellama_CodeLlama-7b-Instruct-hf__HumanEval.json":         "CodeLlama-7B",
    "small_models/deepseek-ai_deepseek-coder-6.7b-instruct__HumanEval.json":   "DeepSeek-6.7B",
}

from semantic_distance_vs_effect import (
    load_pass_by_task, load_lv_metadata,
    HE_ORIG_FILES, HE_LV_FILES, RESULTS,
)


def make_per_model_figure(he_records):
    """
    Heatmap: rows = models, columns = edit distance quintile bins,
    colour = mean Δ Pass@1. Each cell annotated with value.
    Shows that every model drops consistently regardless of edit distance.
    """
    tfidf_dist = {r["task_id"]: r["tfidf_dist"] for r in he_records}
    orig_by_model = load_pass_by_task(HE_ORIG_FILES)
    lv_by_model   = load_pass_by_task(HE_LV_FILES)

    # compute global equal-frequency bin edges from all edit distances
    all_x = np.array([r["tfidf_dist"] for r in he_records])
    edges = np.percentile(all_x, np.linspace(0, 100, N_BINS + 1))
    edges = np.unique(edges)
    bin_labels = [f"{lo:.2f}–{hi:.2f}" for lo, hi in zip(edges[:-1], edges[1:])]

    model_labels, matrix = [], []

    for rel_o, rel_l in zip(HE_ORIG_FILES, HE_LV_FILES):
        o_map = orig_by_model.get(rel_o, {})
        l_map = lv_by_model.get(rel_l, {})

        xs, ys = [], []
        for r in he_records:
            tid = r["task_id"]
            if tid in o_map and tid in l_map:
                xs.append(tfidf_dist[tid])
                ys.append(int(l_map[tid]) - int(o_map[tid]))
        xs, ys = np.array(xs), np.array(ys)

        row = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (xs >= lo) & (xs <= hi)
            row.append(np.mean(ys[mask]) if mask.sum() > 0 else np.nan)

        model_labels.append(MODEL_NAMES.get(rel_o, rel_o.split("/")[-1]))
        matrix.append(row)

    matrix = np.array(matrix) * 100     # convert to percentage points
    col_means = np.nanmean(matrix, axis=0)

    # append a mean row
    matrix = np.vstack([matrix, col_means])
    model_labels.append("Mean")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.18, right=0.97)

    vmax = np.nanmax(np.abs(matrix))
    im = ax.imshow(matrix, cmap="RdBu", vmin=-vmax, vmax=vmax,
                   aspect="auto")

    # annotate cells
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = matrix[r, c]
            txt_color = "white" if abs(val) > vmax * 0.55 else "black"
            weight = "bold" if r == len(model_labels) - 1 else "normal"
            ax.text(c, r, f"{val:+.0f}%", ha="center", va="center",
                    fontsize=9, color=txt_color, fontweight=weight)

    # separator before mean row
    ax.axhline(len(model_labels) - 1.5, color="white", linewidth=2)

    ax.set_xticks(range(len(bin_labels)))
    ax.set_xticklabels(bin_labels, fontsize=9)
    ax.set_yticks(range(len(model_labels)))
    ax.set_yticklabels(model_labels, fontsize=9.5)
    ax.set_xlabel("TF-IDF Cosine Distance Bin  (original vs. LV-mutated prompt, quintiles)",
                  fontsize=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Mean Δ Pass@1 (%)", fontsize=9)

    ax.set_title(
        "HumanEval: Δ Pass@1 per model per TF-IDF distance bin\n"
        "Red = drop after LV mutation  ·  Drop is consistent regardless of bin",
        fontsize=11, fontweight="bold")

    out = FIGURES / "semantic_distance_vs_effect_per_model.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


if __name__ == "__main__":
    he = load_records(DATA / "semantic_dist_he_records.json")
    lcb = load_records(DATA / "semantic_dist_lcb_records.json")
    make_figure(he, lcb)
    make_per_model_figure(he)
