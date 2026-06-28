"""
data_loader.py
--------------
Load and preprocess KDD Cup 2010 Educational Data Mining data.

Dataset: KDD Cup 2010 — Algebra I 2005-2006 (Development set)
Source:  https://pslcdatashop.web.cmu.edu/KDDCup/

The dataset tracks student performance on algebra problems.
Relevant columns used by this framework:
  - Anon Student Id    → student identifier
  - KC(Default)        → knowledge component (skill) name
  - Correct First Attempt → 1 = correct, 0 = incorrect (our BKT signal)
  - Step Name          → problem step

If the real KDD Cup data is not present, a synthetic dataset is generated
that preserves the statistical properties relevant for BKT evaluation.
"""

from __future__ import annotations

import os
import csv
import random
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────

@dataclass
class StudentRecord:
    student_id: str
    skill:      str
    correct:    bool   # True = correct first attempt
    order_id:   int    # sequential order within dataset


# ─────────────────────────────────────────────
# KDD Cup 2010 loader
# ─────────────────────────────────────────────

# Tab-separated; these are the column names in the development set
_STUDENT_COL   = "Anon Student Id"
_SKILL_COL     = "KC(Default)"
_CORRECT_COL   = "Correct First Attempt"
_ORDER_COL     = "Row"


def load_kdd_cup(filepath: str, max_rows: Optional[int] = None) -> List[StudentRecord]:
    """
    Load KDD Cup 2010 data from a tab-separated file.

    Args:
        filepath:  Path to the .txt file (e.g., algebra_2005_2006_train.txt).
        max_rows:  If set, only read this many data rows (for quick tests).

    Returns:
        List of StudentRecord, sorted by order_id.
    """
    records: List[StudentRecord] = []
    with open(filepath, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break

            skill = row.get(_SKILL_COL, "").strip()
            correct_str = row.get(_CORRECT_COL, "").strip()

            # Skip rows with missing skill or correctness info
            if not skill or correct_str not in ("0", "1"):
                continue

            records.append(StudentRecord(
                student_id=row[_STUDENT_COL].strip(),
                skill=skill,
                correct=(correct_str == "1"),
                order_id=i,
            ))

    records.sort(key=lambda r: r.order_id)
    return records


# ─────────────────────────────────────────────
# Grouping utilities
# ─────────────────────────────────────────────

def group_by_student_skill(
    records: List[StudentRecord],
) -> Dict[Tuple[str, str], List[bool]]:
    """
    Group response sequences by (student_id, skill).

    Returns:
        Dict mapping (student_id, skill) → ordered list of correct booleans.
    """
    groups: Dict[Tuple[str, str], List[bool]] = {}
    for r in records:
        key = (r.student_id, r.skill)
        groups.setdefault(key, []).append(r.correct)
    return groups


def get_skill_sequences(
    records: List[StudentRecord],
    skill: str,
) -> List[List[bool]]:
    """
    Return all student response sequences for a given skill.

    Args:
        records: Full list of StudentRecord.
        skill:   Skill name to filter on.

    Returns:
        List of sequences (one per student who attempted this skill).
    """
    groups = group_by_student_skill(records)
    return [seq for (_, s), seq in groups.items() if s == skill]


def get_all_sequences_for_skill(
    records: List[StudentRecord],
    min_attempts: int = 3,
) -> Dict[str, List[List[bool]]]:
    """
    Return per-skill student sequences, filtered by minimum attempt count.

    Args:
        records:      Full dataset.
        min_attempts: Drop sequences shorter than this.

    Returns:
        Dict mapping skill_name → list of student sequences.
    """
    groups = group_by_student_skill(records)
    skill_map: Dict[str, List[List[bool]]] = {}
    for (_, skill), seq in groups.items():
        if len(seq) >= min_attempts:
            skill_map.setdefault(skill, []).append(seq)
    return skill_map


# ─────────────────────────────────────────────
# Synthetic dataset (for offline development)
# ─────────────────────────────────────────────

def generate_synthetic(
    n_students: int = 200,
    n_skills: int = 10,
    min_attempts: int = 5,
    max_attempts: int = 20,
    seed: int = 42,
) -> List[StudentRecord]:
    """
    Generate a synthetic dataset that mimics KDD Cup 2010 statistics.

    Each student is assigned a random "ability" draw.  Each skill has a
    fixed difficulty.  Responses are drawn from a BKT-like generative
    model so that the synthetic data is meaningful for BKT fitting.

    Args:
        n_students:   Number of simulated students.
        n_skills:     Number of knowledge components.
        min_attempts: Minimum attempts per student–skill pair.
        max_attempts: Maximum attempts per student–skill pair.
        seed:         Random seed.

    Returns:
        List of StudentRecord (sorted by order_id).
    """
    rng = random.Random(seed)

    # Skill parameters drawn from plausible BKT ranges
    skills = {}
    for k in range(n_skills):
        skills[f"skill_{k:02d}"] = {
            "p_init":    rng.uniform(0.1, 0.5),
            "p_transit": rng.uniform(0.05, 0.3),
            "p_slip":    rng.uniform(0.05, 0.2),
            "p_guess":   rng.uniform(0.1, 0.3),
        }

    records: List[StudentRecord] = []
    order_id = 0

    for sid in range(n_students):
        student_id = f"student_{sid:04d}"
        # Each student attempts a random subset of skills
        n_skills_attempted = rng.randint(1, n_skills)
        attempted = rng.sample(list(skills.keys()), n_skills_attempted)

        for skill_name in attempted:
            p = skills[skill_name]
            p_known = p["p_init"]
            n_attempts = rng.randint(min_attempts, max_attempts)

            for _ in range(n_attempts):
                # Generate response from generative BKT model
                if p_known >= rng.random():
                    correct = rng.random() >= p["p_slip"]
                else:
                    correct = rng.random() < p["p_guess"]

                records.append(StudentRecord(
                    student_id=student_id,
                    skill=skill_name,
                    correct=correct,
                    order_id=order_id,
                ))
                order_id += 1

                # BKT update
                s, g, t = p["p_slip"], p["p_guess"], p["p_transit"]
                if correct:
                    num = p_known * (1 - s)
                    den = num + (1 - p_known) * g
                else:
                    num = p_known * s
                    den = num + (1 - p_known) * (1 - g)
                p_known = (num / den if den > 1e-10 else p_known)
                p_known = p_known + (1 - p_known) * t

    records.sort(key=lambda r: r.order_id)
    return records


# ─────────────────────────────────────────────
# Auto-select: real data if present, else synthetic
# ─────────────────────────────────────────────

_KDD_PATHS = [
    "data/algebra_2005_2006_train.txt",
    "data/algebra_2005_2006_dev.txt",
    "data/kdd_cup_2010.txt",
]


def load_dataset(
    data_dir: str = "data",
    max_rows: Optional[int] = None,
    synthetic_fallback: bool = True,
) -> Tuple[List[StudentRecord], str]:
    """
    Load KDD Cup 2010 data, falling back to synthetic if not found.

    Returns:
        (records, source_label) where source_label is 'kdd_cup' or 'synthetic'.
    """
    for rel_path in _KDD_PATHS:
        full_path = os.path.join(data_dir, os.path.basename(rel_path))
        if os.path.exists(full_path):
            records = load_kdd_cup(full_path, max_rows=max_rows)
            return records, "kdd_cup"

    if not synthetic_fallback:
        raise FileNotFoundError(
            f"KDD Cup 2010 data not found. Expected one of: {_KDD_PATHS}\n"
            "Download from https://pslcdatashop.web.cmu.edu/KDDCup/"
        )

    records = generate_synthetic()
    return records, "synthetic"


# ─────────────────────────────────────────────
# Dataset summary
# ─────────────────────────────────────────────

def describe(records: List[StudentRecord]) -> dict:
    """Return a summary dict of the dataset."""
    students = {r.student_id for r in records}
    skills   = {r.skill for r in records}
    n_correct = sum(1 for r in records if r.correct)
    return {
        "n_records":   len(records),
        "n_students":  len(students),
        "n_skills":    len(skills),
        "n_correct":   n_correct,
        "accuracy":    round(n_correct / len(records), 4) if records else 0.0,
        "skills":      sorted(skills),
    }


if __name__ == "__main__":
    records, source = load_dataset()
    info = describe(records)
    print(f"Dataset source : {source}")
    print(f"Records        : {info['n_records']:,}")
    print(f"Students       : {info['n_students']:,}")
    print(f"Skills         : {info['n_skills']:,}")
    print(f"Overall accuracy: {info['accuracy']:.1%}")
    print(f"Skills: {', '.join(info['skills'][:5])}{'...' if len(info['skills']) > 5 else ''}")
