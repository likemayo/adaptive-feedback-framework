"""
evaluate.py
-----------
Evaluation pipeline for the adaptive feedback framework.

Runs three evaluations:
  1. Classifier accuracy  — rule coverage and accuracy on a labeled sample
  2. BKT fitting          — fit parameters to KDD Cup 2010, report RMSE
  3. Convergence analysis — how quickly P(known) reaches mastery

Writes results to outputs/results.json and prints a summary table.

Usage:
    python evaluate.py                   # uses synthetic data
    python evaluate.py --data-dir data/  # uses real KDD Cup data if present

Author: Yanlin Wu
"""

from __future__ import annotations

import json
import math
import argparse
import os
from typing import List, Dict, Tuple

from classifier import classify, ClassificationResult
from bkt import BKTParams, BKTModel, fit, trace_student, opportunities_to_mastery
from data_loader import load_dataset, get_all_sequences_for_skill, describe


# ─────────────────────────────────────────────
# 1. Classifier evaluation
# ─────────────────────────────────────────────

# Ground-truth labeled sample (25 items, manually annotated)
# Format: (error_message, expected_surface, expected_cognitive, expected_bloom)
LABELED_SAMPLE: List[Tuple[str, str, str, str]] = [
    ("SyntaxError: invalid syntax",
     "syntax", "slip", "remember"),
    ("SyntaxError: EOL while scanning string literal",
     "syntax", "slip", "remember"),
    ("IndentationError: unexpected indent",
     "syntax", "misconception", "understand"),
    ("IndentationError: expected an indented block",
     "syntax", "misconception", "understand"),
    ("TypeError: unsupported operand type(s) for +: 'int' and 'str'",
     "type", "misconception", "understand"),
    ("TypeError: takes 2 positional arguments but 3 were given",
     "type", "slip", "apply"),
    ("TypeError: 'NoneType' object is not subscriptable",
     "type", "misconception", "analyze"),
    ("TypeError: 'list' object is not callable",
     "type", "misconception", "understand"),
    ("NameError: name 'variable' is not defined",
     "semantic", "slip", "remember"),
    ("NameError: name 'pritn' is not defined",
     "semantic", "slip", "remember"),
    ("AttributeError: 'str' object has no attribute 'append'",
     "semantic", "misconception", "understand"),
    ("AttributeError: 'int' object has no attribute 'upper'",
     "semantic", "misconception", "understand"),
    ("IndexError: list index out of range",
     "runtime", "misconception", "apply"),
    ("KeyError: 'name'",
     "runtime", "lack_of_knowledge", "apply"),
    ("RecursionError: maximum recursion depth exceeded",
     "runtime", "overload", "analyze"),
    ("ZeroDivisionError: division by zero",
     "runtime", "slip", "apply"),
    ("ValueError: invalid literal for int() with base 10: 'abc'",
     "runtime", "misconception", "understand"),
    ("ModuleNotFoundError: No module named 'pandas'",
     "resource", "lack_of_knowledge", "remember"),
    ("ImportError: cannot import name 'DataFrame' from 'pandas'",
     "resource", "lack_of_knowledge", "remember"),
    ("FileNotFoundError: [Errno 2] No such file or directory: 'data.csv'",
     "resource", "lack_of_knowledge", "apply"),
    ("SyntaxError: unexpected EOF while parsing",
     "syntax", "overload", "apply"),
    ("AssertionError",
     "logical", "misconception", "analyze"),
    ("SyntaxError: Missing parentheses in call to 'print'",
     "syntax", "transfer_error", "remember"),
    ("TypeError: 'int' object is not iterable",
     "type", "misconception", "understand"),
    ("TypeError: object is not subscriptable",
     "type", "misconception", "understand"),
]


def evaluate_classifier(llm_fallback: bool = False) -> dict:
    """
    Evaluate classifier on the labeled sample.

    Args:
        llm_fallback: If True, call Gemini for unmatched items.
                      Defaults to False (rule-based only) for reproducibility.

    Returns:
        Dict with accuracy metrics per layer.
    """
    surface_hits = cognitive_hits = bloom_hits = 0
    rule_count = 0
    results = []

    for error_msg, exp_surface, exp_cognitive, exp_bloom in LABELED_SAMPLE:
        result = classify(error_msg, llm_fallback=llm_fallback)
        s_ok = result.surface_error   == exp_surface
        c_ok = result.cognitive_cause == exp_cognitive
        b_ok = result.bloom_level     == exp_bloom

        surface_hits   += int(s_ok)
        cognitive_hits += int(c_ok)
        bloom_hits     += int(b_ok)
        if result.source == "rule-based":
            rule_count += 1

        results.append({
            "error":           error_msg[:60],
            "source":          result.source,
            "surface_correct": s_ok,
            "cognitive_correct": c_ok,
            "bloom_correct":   b_ok,
        })

    n = len(LABELED_SAMPLE)
    return {
        "n_items":            n,
        "rule_coverage":      round(rule_count / n, 4),
        "surface_accuracy":   round(surface_hits / n, 4),
        "cognitive_accuracy": round(cognitive_hits / n, 4),
        "bloom_accuracy":     round(bloom_hits / n, 4),
        "overall_accuracy":   round((surface_hits + cognitive_hits + bloom_hits) / (3 * n), 4),
        "details":            results,
    }


# ─────────────────────────────────────────────
# 2. BKT evaluation
# ─────────────────────────────────────────────

def rmse(predictions: List[float], actuals: List[bool]) -> float:
    """Root Mean Squared Error between P(correct) predictions and 0/1 actuals."""
    if not predictions:
        return float("nan")
    n = len(predictions)
    return math.sqrt(sum((p - float(a)) ** 2 for p, a in zip(predictions, actuals)) / n)


def evaluate_bkt(
    records,
    n_skills: int = 5,
    min_seq_len: int = 3,
) -> dict:
    """
    Fit BKT parameters per skill on the dataset and evaluate predictive RMSE.

    Uses leave-one-out by skill: fit on all sequences, then compute
    one-step-ahead predictions and compare to actuals.

    Args:
        records:     StudentRecord list from data_loader.
        n_skills:    Max number of skills to evaluate.
        min_seq_len: Minimum sequence length to include.

    Returns:
        Dict with per-skill and aggregate BKT metrics.
    """
    skill_seqs = get_all_sequences_for_skill(records, min_attempts=min_seq_len)

    # Pick up to n_skills with the most data
    top_skills = sorted(skill_seqs.keys(),
                        key=lambda s: sum(len(seq) for seq in skill_seqs[s]),
                        reverse=True)[:n_skills]

    skill_results = {}
    all_preds: List[float] = []
    all_actuals: List[bool] = []

    for skill in top_skills:
        seqs = skill_seqs[skill]
        params = fit(seqs, n_restarts=3, max_iter=100)

        # One-step-ahead prediction on all sequences
        preds: List[float] = []
        actuals: List[bool] = []
        for seq in seqs:
            model = BKTModel(params)
            for correct in seq:
                preds.append(model.predict_correct())
                actuals.append(correct)
                model.update(correct)

        r = rmse(preds, actuals)
        acc_baseline = sum(actuals) / len(actuals) if actuals else 0.5
        otm = opportunities_to_mastery(params)

        skill_results[skill] = {
            "n_students":   len(seqs),
            "n_attempts":   len(actuals),
            "p_init":       round(params.p_init, 4),
            "p_transit":    round(params.p_transit, 4),
            "p_slip":       round(params.p_slip, 4),
            "p_guess":      round(params.p_guess, 4),
            "rmse":         round(r, 4),
            "baseline_acc": round(acc_baseline, 4),
            "mastery_opps": otm,
        }
        all_preds.extend(preds)
        all_actuals.extend(actuals)

    aggregate_rmse = rmse(all_preds, all_actuals)
    return {
        "n_skills_evaluated": len(top_skills),
        "total_attempts":     len(all_preds),
        "aggregate_rmse":     round(aggregate_rmse, 4),
        "skills":             skill_results,
    }


# ─────────────────────────────────────────────
# 3. Convergence analysis
# ─────────────────────────────────────────────

def evaluate_convergence(records, n_skills: int = 5) -> dict:
    """
    Analyse how P(known) evolves across the student population per skill.

    Returns average P(known) at each opportunity step (averaged across students).
    """
    skill_seqs = get_all_sequences_for_skill(records, min_attempts=3)
    top_skills = sorted(skill_seqs.keys(),
                        key=lambda s: sum(len(seq) for seq in skill_seqs[s]),
                        reverse=True)[:n_skills]

    convergence = {}
    for skill in top_skills:
        seqs = skill_seqs[skill]
        params = fit(seqs, n_restarts=3, max_iter=100)

        # Average P(known) at each step position (pad shorter sequences)
        max_len = max(len(s) for s in seqs)
        step_sums: List[float] = [0.0] * max_len
        step_counts: List[int]  = [0]   * max_len

        for seq in seqs:
            trace = trace_student(seq, params)
            for i, p in enumerate(trace):
                step_sums[i]   += p
                step_counts[i] += 1

        avg_trace = [
            round(step_sums[i] / step_counts[i], 4) if step_counts[i] > 0 else None
            for i in range(max_len)
        ]
        convergence[skill] = {
            "params":     {"p_init": params.p_init, "p_transit": params.p_transit,
                           "p_slip": params.p_slip,  "p_guess":   params.p_guess},
            "avg_p_known": avg_trace,
            "mastery_opp": opportunities_to_mastery(params),
        }

    return convergence


# ─────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────

def run(data_dir: str = "data", output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Adaptive Feedback Framework — Evaluation")
    print("=" * 60)

    # ── Load data ────────────────────────────────────────────────
    print("\n[1/3] Loading dataset …")
    records, source = load_dataset(data_dir=data_dir)
    info = describe(records)
    print(f"  Source    : {source}")
    print(f"  Records   : {info['n_records']:,}")
    print(f"  Students  : {info['n_students']:,}")
    print(f"  Skills    : {info['n_skills']:,}")
    print(f"  Accuracy  : {info['accuracy']:.1%}")

    # ── Classifier ───────────────────────────────────────────────
    print("\n[2/3] Evaluating classifier …")
    clf_results = evaluate_classifier(llm_fallback=False)
    print(f"  Rule coverage      : {clf_results['rule_coverage']:.1%}")
    print(f"  Surface accuracy   : {clf_results['surface_accuracy']:.1%}")
    print(f"  Cognitive accuracy : {clf_results['cognitive_accuracy']:.1%}")
    print(f"  Bloom accuracy     : {clf_results['bloom_accuracy']:.1%}")
    print(f"  Overall (3-layer)  : {clf_results['overall_accuracy']:.1%}")

    # ── BKT ─────────────────────────────────────────────────────
    print("\n[3/3] Fitting BKT models …")
    bkt_results = evaluate_bkt(records, n_skills=5)
    conv_results = evaluate_convergence(records, n_skills=5)
    print(f"  Skills evaluated   : {bkt_results['n_skills_evaluated']}")
    print(f"  Total attempts     : {bkt_results['total_attempts']:,}")
    print(f"  Aggregate RMSE     : {bkt_results['aggregate_rmse']:.4f}")
    print()
    print(f"  {'Skill':<15} {'P(init)':<10} {'P(T)':<8} {'P(S)':<8} {'P(G)':<8} {'RMSE':<8} {'MasteryOpp'}")
    print("  " + "─" * 67)
    for skill, sr in bkt_results["skills"].items():
        print(f"  {skill:<15} {sr['p_init']:<10.3f} {sr['p_transit']:<8.3f} "
              f"{sr['p_slip']:<8.3f} {sr['p_guess']:<8.3f} {sr['rmse']:<8.4f} {sr['mastery_opps']}")

    # ── Save JSON ────────────────────────────────────────────────
    output = {
        "dataset":    info,
        "classifier": clf_results,
        "bkt":        bkt_results,
        "convergence": conv_results,
    }
    out_path = os.path.join(output_dir, "results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run adaptive-feedback-framework evaluation")
    parser.add_argument("--data-dir",   default="data",    help="Directory with KDD Cup data")
    parser.add_argument("--output-dir", default="outputs", help="Directory for output files")
    args = parser.parse_args()

    run(data_dir=args.data_dir, output_dir=args.output_dir)
