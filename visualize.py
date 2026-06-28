"""
visualize.py
------------
Produce publication-quality figures for the paper.

Figures generated
-----------------
  Fig 1 — Three-layer classifier accuracy (rule-based, 25-item benchmark)
  Fig 2 — BKT knowledge convergence curves (P(known) vs. opportunity)
  Fig 3 — Fitted BKT parameters per skill (grouped bar)
  Fig 4 — Cognitive cause distribution in real student data (Refactory)
  Fig 5 — Bloom's level × cognitive cause breakdown per question (Refactory)

Usage:
    python visualize.py
    python visualize.py --results outputs/results.json \\
                        --refactory outputs/refactory_results.json \\
                        --out outputs/

Author: Yanlin Wu
"""

from __future__ import annotations

import json
import os
import argparse
from collections import Counter
from typing import Dict, List, Optional


def _require_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        return plt, np
    except ImportError:
        raise ImportError("Run: pip install matplotlib numpy")


# ─────────────────────────────────────────────
# Fig 1 — Classifier accuracy (25-item benchmark)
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
    ax.bar(x, wrong_counts, width, bottom=correct_counts,
           label="Incorrect", color="#EF5350", alpha=0.7)

    for bar, c in zip(bars_correct, correct_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                f"{c}/{len(details)}", ha="center", va="center",
                color="white", fontweight="bold", fontsize=11)

    for i, c in enumerate(correct_counts):
        ax.text(x[i], len(details) * 1.08, f"{c/len(details):.0%}",
                ha="center", va="bottom", fontsize=10, color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylabel("Number of items", fontsize=11)
    ax.set_title("Three-Layer Classifier Accuracy\n(Rule-based, n=25 labeled items)", fontsize=12)
    ax.set_ylim(0, len(details) * 1.15)
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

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
        ax.plot(range(1, len(trace) + 1), trace, "-o", markersize=4,
                linewidth=2, label=skill, color=color)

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
# Fig 3 — BKT parameter comparison
# ─────────────────────────────────────────────

def fig_bkt_parameters(bkt_results: dict, out_path: str):
    plt, np = _require_matplotlib()

    skills = list(bkt_results["skills"].keys())
    param_names  = ["p_init", "p_transit", "p_slip", "p_guess"]
    param_labels = ["P(init)", "P(transit)", "P(slip)", "P(guess)"]
    colors = ["#1E88E5", "#43A047", "#FB8C00", "#E53935"]

    x = np.arange(len(skills))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (pname, plabel, color) in enumerate(zip(param_names, param_labels, colors)):
        values = [bkt_results["skills"][s][pname] for s in skills]
        offset = (i - len(param_names) / 2 + 0.5) * width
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
# Fig 4 — Cognitive cause distribution (Refactory real students)
# ─────────────────────────────────────────────

def fig_refactory_cognitive(refactory_results: list, out_path: str):
    """
    Two pie charts from real Refactory student submissions:
      Left  — cognitive cause distribution
      Right — surface error distribution
    Only includes submissions that were actually classified (not skipped).
    """
    plt, np = _require_matplotlib()

    classified = [r for r in refactory_results if r.get("cognitive_cause")]
    cognitive_counts = Counter(r["cognitive_cause"] for r in classified)
    surface_counts   = Counter(r["surface_error"]   for r in classified)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    cog_colors = {
        "misconception":      "#1565C0",
        "lack_of_knowledge":  "#2E7D32",
        "slip":               "#E65100",
        "overload":           "#6A1B9A",
        "transfer_error":     "#AD1457",
    }
    surf_colors = {
        "syntax":    "#1565C0",
        "runtime":   "#2E7D32",
        "logical":   "#E65100",
        "semantic":  "#6A1B9A",
        "type":      "#AD1457",
        "resource":  "#00838F",
    }

    def _pie(ax, counts, color_map, title):
        labels = list(counts.keys())
        sizes  = [counts[l] for l in labels]
        colors = [color_map.get(l, "#999") for l in labels]
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, autopct="%1.0f%%",
            colors=colors, startangle=140, pctdistance=0.78,
        )
        for t in autotexts:
            t.set_fontsize(9)
        ax.set_title(title, fontsize=11)

    _pie(ax1, cognitive_counts, cog_colors,
         f"Cognitive Cause Distribution\n(Zehetmeier 2015, n={len(classified)})")
    _pie(ax2, surface_counts,   surf_colors,
         f"Surface Error Distribution\n(IEEE 1044-2009, n={len(classified)})")

    plt.suptitle("Real Student Error Taxonomy — Refactory Dataset (NUS)", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────
# Fig 5 — Bloom × cognitive cause per question
# ─────────────────────────────────────────────

def fig_refactory_by_question(refactory_results: list, out_path: str):
    """
    Grouped bar chart: for each question, show how many submissions were
    classified as each cognitive cause. Gives a per-assignment view of
    where students struggle most.
    """
    plt, np = _require_matplotlib()

    classified = [r for r in refactory_results if r.get("cognitive_cause")]
    questions  = sorted({r["question"] for r in classified})
    causes     = ["misconception", "lack_of_knowledge", "slip", "overload", "transfer_error"]
    cause_colors = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A", "#AD1457"]

    # count[question][cause]
    count: Dict[str, Counter] = {q: Counter() for q in questions}
    for r in classified:
        count[r["question"]][r["cognitive_cause"]] += 1

    x = np.arange(len(questions))
    n_causes = len(causes)
    width = 0.14

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (cause, color) in enumerate(zip(causes, cause_colors)):
        values = [count[q][cause] for q in questions]
        offset = (i - n_causes / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=cause, color=color, alpha=0.85)
        for bar, v in zip(bars, values):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        str(v), ha="center", va="bottom", fontsize=7, color="#333")

    q_labels = [q.replace("question_", "Q") for q in questions]
    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=10)
    ax.set_ylabel("Number of submissions", fontsize=11)
    ax.set_title("Cognitive Cause Breakdown per Assignment\n(Refactory dataset, real student submissions)",
                 fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────

def run(
    results_path:   str = "outputs/results.json",
    refactory_path: str = "outputs/refactory_results.json",
    out_dir:        str = "outputs",
):
    os.makedirs(out_dir, exist_ok=True)

    with open(results_path) as f:
        results = json.load(f)

    refactory_results = []
    if os.path.exists(refactory_path):
        with open(refactory_path) as f:
            refactory_results = json.load(f)
    else:
        print(f"  Warning: {refactory_path} not found — skipping Figs 4 & 5")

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
    if refactory_results:
        fig_refactory_cognitive(
            refactory_results,
            os.path.join(out_dir, "fig4_refactory_cognitive.png"),
        )
        fig_refactory_by_question(
            refactory_results,
            os.path.join(out_dir, "fig5_refactory_by_question.png"),
        )

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("--results",   default="outputs/results.json")
    parser.add_argument("--refactory", default="outputs/refactory_results.json")
    parser.add_argument("--out",       default="outputs")
    args = parser.parse_args()
    run(results_path=args.results, refactory_path=args.refactory, out_dir=args.out)
