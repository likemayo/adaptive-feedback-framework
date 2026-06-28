"""
visualize.py
------------
Produce publication-quality figures for the paper.

Figures generated:
  Fig 1 — Classifier taxonomy breakdown (stacked bar)
  Fig 2 — BKT convergence curves (P(known) vs. opportunity)
  Fig 3 — BKT parameter comparison across skills (radar / grouped bar)
  Fig 4 — Error type distribution in the labeled sample

Usage:
    python visualize.py                          # reads outputs/results.json
    python visualize.py --results outputs/results.json --out outputs/

Author: Yanlin Wu
"""

from __future__ import annotations

import json
import os
import argparse
from typing import Dict, List, Optional


def _require_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive backend (safe for scripts)
        import matplotlib.pyplot as plt
        import numpy as np
        return plt, np
    except ImportError:
        raise ImportError(
            "matplotlib and numpy are required for visualisations.\n"
            "Run: pip install matplotlib numpy"
        )


# ─────────────────────────────────────────────
# Fig 1 — Classifier breakdown
# ─────────────────────────────────────────────

def fig_classifier_breakdown(clf_results: dict, out_path: str):
    plt, np = _require_matplotlib()

    details = clf_results["details"]
    categories = ["Surface Error", "Cognitive Cause", "Bloom's Level"]
    correct_counts = [
        sum(d["surface_correct"]   for d in details),
        sum(d["cognitive_correct"] for d in details),
        sum(d["bloom_correct"]     for d in details),
    ]
    wrong_counts = [len(details) - c for c in correct_counts]

    x = np.arange(len(categories))
    width = 0.5

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars_correct = ax.bar(x, correct_counts, width, label="Correct", color="#2196F3")
    bars_wrong   = ax.bar(x, wrong_counts,   width, bottom=correct_counts,
                          label="Incorrect", color="#EF5350", alpha=0.7)

    for bar, c in zip(bars_correct, correct_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                f"{c}/{len(details)}", ha="center", va="center",
                color="white", fontweight="bold", fontsize=11)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylabel("Number of items", fontsize=11)
    ax.set_title("Three-Layer Classifier Accuracy\n(Rule-based, n=25 labeled items)", fontsize=12)
    ax.set_ylim(0, len(details) * 1.15)
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    # Accuracy annotation
    for i, c in enumerate(correct_counts):
        acc = c / len(details)
        ax.text(x[i], len(details) * 1.08, f"{acc:.0%}",
                ha="center", va="bottom", fontsize=10, color="#333")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────
# Fig 2 — BKT convergence curves
# ─────────────────────────────────────────────

def fig_bkt_convergence(conv_results: dict, out_path: str, mastery_threshold: float = 0.95):
    plt, np = _require_matplotlib()

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A", "#AD1457"]
    for (skill, data), color in zip(conv_results.items(), colors):
        trace = [p for p in data["avg_p_known"] if p is not None]
        steps = list(range(1, len(trace) + 1))
        ax.plot(steps, trace, "-o", markersize=4, linewidth=2,
                label=skill, color=color)

    # Mastery threshold line
    ax.axhline(mastery_threshold, color="gray", linestyle="--", linewidth=1.2,
               label=f"Mastery threshold ({mastery_threshold:.0%})")

    ax.set_xlabel("Opportunity Number", fontsize=11)
    ax.set_ylabel("Average P(known)", fontsize=11)
    ax.set_title("BKT Knowledge Convergence per Skill\n(Average across students)", fontsize=12)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────
# Fig 3 — BKT parameter comparison (grouped bar)
# ─────────────────────────────────────────────

def fig_bkt_parameters(bkt_results: dict, out_path: str):
    plt, np = _require_matplotlib()

    skills = list(bkt_results["skills"].keys())
    param_names = ["p_init", "p_transit", "p_slip", "p_guess"]
    param_labels = ["P(init)", "P(transit)", "P(slip)", "P(guess)"]
    colors = ["#1E88E5", "#43A047", "#FB8C00", "#E53935"]

    x = np.arange(len(skills))
    n_params = len(param_names)
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (pname, plabel, color) in enumerate(zip(param_names, param_labels, colors)):
        values = [bkt_results["skills"][s][pname] for s in skills]
        offset = (i - n_params / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=plabel, color=color, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(skills, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Parameter value", fontsize=11)
    ax.set_title("Fitted BKT Parameters per Skill", fontsize=12)
    ax.set_ylim(0.0, 0.75)
    ax.legend(loc="upper right", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────
# Fig 4 — Error type distribution
# ─────────────────────────────────────────────

def fig_error_distribution(clf_results: dict, out_path: str):
    plt, np = _require_matplotlib()

    from collections import Counter

    # We reconstruct distribution from the ground-truth labels
    from evaluate import LABELED_SAMPLE
    surface_counts = Counter(exp_surface for _, exp_surface, _, _ in LABELED_SAMPLE)
    cognitive_counts = Counter(exp_cognitive for _, _, exp_cognitive, _ in LABELED_SAMPLE)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # Surface errors
    labels1 = list(surface_counts.keys())
    sizes1  = [surface_counts[l] for l in labels1]
    colors1 = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A", "#AD1457", "#00838F"]
    wedges1, texts1, autotexts1 = ax1.pie(
        sizes1, labels=labels1, autopct="%1.0f%%", colors=colors1[:len(labels1)],
        startangle=140, pctdistance=0.75
    )
    for t in autotexts1:
        t.set_fontsize(9)
    ax1.set_title("Surface Error Distribution\n(IEEE 1044-2009)", fontsize=11)

    # Cognitive causes
    labels2 = list(cognitive_counts.keys())
    sizes2  = [cognitive_counts[l] for l in labels2]
    colors2 = ["#F57F17", "#1B5E20", "#880E4F", "#01579B", "#BF360C"]
    wedges2, texts2, autotexts2 = ax2.pie(
        sizes2, labels=labels2, autopct="%1.0f%%", colors=colors2[:len(labels2)],
        startangle=140, pctdistance=0.75
    )
    for t in autotexts2:
        t.set_fontsize(9)
    ax2.set_title("Cognitive Cause Distribution\n(Zehetmeier 2015)", fontsize=11)

    plt.suptitle("Error Taxonomy Distribution in Labeled Sample (n=25)", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────

def run(results_path: str = "outputs/results.json", out_dir: str = "outputs"):
    os.makedirs(out_dir, exist_ok=True)

    with open(results_path) as f:
        results = json.load(f)

    print("Generating figures …")
    fig_classifier_breakdown(
        results["classifier"],
        os.path.join(out_dir, "fig1_classifier_accuracy.png"),
    )
    fig_bkt_convergence(
        results["convergence"],
        os.path.join(out_dir, "fig2_bkt_convergence.png"),
    )
    fig_bkt_parameters(
        results["bkt"],
        os.path.join(out_dir, "fig3_bkt_parameters.png"),
    )
    fig_error_distribution(
        results["classifier"],
        os.path.join(out_dir, "fig4_error_distribution.png"),
    )
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("--results", default="outputs/results.json",
                        help="Path to results.json from evaluate.py")
    parser.add_argument("--out", default="outputs",
                        help="Output directory for figures")
    args = parser.parse_args()
    run(results_path=args.results, out_dir=args.out)
