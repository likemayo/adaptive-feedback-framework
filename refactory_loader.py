"""
refactory_loader.py
-------------------
Load and run the Refactory dataset through the code-aware classifier.

The Refactory dataset (NUS, 2019) contains 1,946 buggy Python student
submissions across 5 programming questions. Each submission is a real
student's code that either:
  - fails test cases (wrong/ folder) — logical errors
  - raises a runtime exception (fail/ folder) — runtime/syntax errors

Since the dataset does not include error messages (it has buggy code but
does not execute it), we do two things:
  1. Run the buggy code in a subprocess sandbox to capture real error messages
  2. Feed (code + error_message) into code_classifier

Author: Yanlin Wu
"""

from __future__ import annotations

import os
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from code_classifier import classify_with_code
from llm_backends import LLMBackend, GroqBackend

# ─────────────────────────────────────────────
# Refactory data structure
# ─────────────────────────────────────────────

REFACTORY_ROOT = Path("data/refactory/extracted/data")

QUESTIONS = {
    "question_1": "search(x, seq) — binary search in sorted sequence",
    "question_2": "search(x, seq) — sequential search variant",
    "question_3": "find_last(x, seq) — find last occurrence",
    "question_4": "count_matches(x, seq) — count elements ≤ x",
    "question_5": "comp(x, seq) — complement of a set",
}


@dataclass
class RefactorySubmission:
    question:      str        # e.g. "question_1"
    filename:      str        # e.g. "wrong_1_173.py"
    category:      str        # "wrong" (logic) or "fail" (runtime/syntax)
    code:          str        # full source code
    error_message: Optional[str] = None   # populated after execution
    line_number:   Optional[int] = None


# ─────────────────────────────────────────────
# Dataset loader
# ─────────────────────────────────────────────

def iter_submissions(
    root:       Path = REFACTORY_ROOT,
    categories: Tuple[str, ...] = ("wrong", "fail"),
    questions:  Optional[List[str]] = None,
    max_per_question: int = 999,
) -> Iterator[RefactorySubmission]:
    """
    Yield RefactorySubmission for each buggy file in the dataset.

    Args:
        root:              Path to extracted/ directory.
        categories:        Which subfolders to include.
        questions:         Subset of question names; None = all five.
        max_per_question:  Cap per question (useful for quick tests).
    """
    question_dirs = sorted(root.iterdir()) if root.exists() else []

    for q_dir in question_dirs:
        if not q_dir.is_dir():
            continue
        if questions and q_dir.name not in questions:
            continue

        for category in categories:
            cat_dir = q_dir / "code" / category
            if not cat_dir.exists():
                continue

            count = 0
            for py_file in sorted(cat_dir.glob("*.py")):
                if count >= max_per_question:
                    break
                code = py_file.read_text(encoding="utf-8", errors="replace")
                yield RefactorySubmission(
                    question=q_dir.name,
                    filename=py_file.name,
                    category=category,
                    code=code,
                )
                count += 1


# ─────────────────────────────────────────────
# Sandbox execution (capture real error messages)
# ─────────────────────────────────────────────

# Minimal test inputs per question so the function is actually called
_TEST_DRIVERS = {
    "question_1": "print(search(3, (1,2,4,5)))",
    "question_2": "print(search(3, (1,2,4,5)))",
    "question_3": "print(find_last(3, (1,3,2,3)))",
    "question_4": "print(count_matches(3, (1,2,3,4)))",
    "question_5": "print(comp(3, (1,2,4,5)))",
}

_TIMEOUT = 5  # seconds


def execute_submission(sub: RefactorySubmission) -> Tuple[Optional[str], Optional[int]]:
    """
    Run the student code in a subprocess and capture any exception.

    Returns:
        (error_message, line_number) or (None, None) if it ran cleanly.
    """
    driver = _TEST_DRIVERS.get(sub.question, "")
    full_code = sub.code + "\n" + driver

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as f:
        f.write(full_code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip()
            # Extract line number from traceback
            line_num = None
            for line in stderr.splitlines():
                if 'line' in line and tmp_path in line:
                    parts = line.split("line")
                    try:
                        line_num = int(parts[-1].strip().rstrip(","))
                    except ValueError:
                        pass
            # Return last meaningful line as error message
            error_lines = [l for l in stderr.splitlines() if l.strip()]
            error_msg = error_lines[-1] if error_lines else stderr
            return error_msg, line_num
    except subprocess.TimeoutExpired:
        return "TimeoutError: execution exceeded time limit", None
    except Exception as e:
        return str(e), None
    finally:
        os.unlink(tmp_path)

    return None, None  # ran without error


# ─────────────────────────────────────────────
# Classification runner
# ─────────────────────────────────────────────

def _classify_with_retry(
    sub:         RefactorySubmission,
    error_msg:   str,
    line_num:    Optional[int],
    backend:     LLMBackend,
    max_retries: int = 5,
):
    """
    Call classify_with_code with exponential backoff on rate-limit errors.

    Groq's free tier enforces a daily token limit. When it's hit, the API
    returns HTTP 429. We wait the time Groq specifies in the error message
    (parsed from 'Please try again in Xm Ys') then retry.
    """
    import re as _re

    for attempt in range(max_retries):
        try:
            return classify_with_code(
                student_code=sub.code,
                error_message=error_msg,
                line_number=line_num,
                backend=backend,
            )
        except Exception as e:
            msg = str(e)
            if "429" in msg or "rate_limit" in msg.lower():
                # Parse wait time from Groq message e.g. "try again in 8m10.752s"
                wait = 60  # default fallback
                m = _re.search(r"try again in (?:(\d+)m)?(?:([\d.]+)s)?", msg)
                if m:
                    minutes = int(m.group(1) or 0)
                    seconds = float(m.group(2) or 0)
                    wait = minutes * 60 + seconds + 5  # +5s buffer

                if attempt < max_retries - 1:
                    print(f"rate limit — waiting {wait:.0f}s (attempt {attempt+1}/{max_retries}) ...", end=" ", flush=True)
                    time.sleep(wait)
                else:
                    raise
            else:
                raise

    raise RuntimeError("Max retries exceeded")


def run_classification(
    backend:          LLMBackend,
    max_per_question: int = 10,
    questions:        Optional[List[str]] = None,
    output_path:      str = "outputs/refactory_results.json",
) -> List[dict]:
    """
    Run the full pipeline on Refactory submissions and save results.

    Args:
        backend:          LLM backend (e.g. GroqBackend()).
        max_per_question: How many submissions to process per question.
        questions:        Subset of questions; None = all five.
        output_path:      Where to save the JSON results.

    Returns:
        List of result dicts.
    """
    submissions = list(iter_submissions(
        max_per_question=max_per_question,
        questions=questions,
    ))

    print(f"Loaded {len(submissions)} submissions from Refactory")
    print(f"Running classification with backend: {backend.name}\n")

    results = []
    for i, sub in enumerate(submissions, 1):
        print(f"  [{i:3}/{len(submissions)}] {sub.question}/{sub.filename} ... ", end="", flush=True)

        # Step 1: execute to get real error message
        error_msg, line_num = execute_submission(sub)

        if error_msg is None:
            # Code ran without error — skip (it's a "wrong answer" that doesn't crash)
            # We label these as logical errors without LLM
            result = {
                "question":      sub.question,
                "filename":      sub.filename,
                "category":      sub.category,
                "error_message": "No exception — wrong output (logical error)",
                "surface_error": "logical",
                "cognitive_cause": None,
                "bloom_level":   None,
                "reasoning":     "Code ran without error; logical error requires test-case comparison.",
                "source":        "skipped-no-exception",
                "confidence":    0.0,
            }
            print("no exception (logical)")
        else:
            # Step 2: classify with full code context
            try:
                classification = _classify_with_retry(
                    sub=sub,
                    error_msg=error_msg,
                    line_num=line_num,
                    backend=backend,
                )
                result = {
                    "question":        sub.question,
                    "filename":        sub.filename,
                    "category":        sub.category,
                    "error_message":   error_msg,
                    "line_number":     line_num,
                    **classification.to_dict(),
                }
                print(f"{classification.surface_error} / {classification.cognitive_cause} [{classification.source}]")
            except Exception as e:
                result = {
                    "question":    sub.question,
                    "filename":    sub.filename,
                    "category":    sub.category,
                    "error_message": error_msg,
                    "error":       str(e),
                    "source":      "error",
                }
                print(f"ERROR: {e}")

        results.append(result)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    _print_summary(results)
    print(f"\nResults saved to {output_path}")
    return results


# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────

def _print_summary(results: List[dict]):
    from collections import Counter

    classified = [r for r in results if r.get("cognitive_cause")]
    surface    = Counter(r.get("surface_error")   for r in classified)
    cognitive  = Counter(r.get("cognitive_cause") for r in classified)
    bloom      = Counter(r.get("bloom_level")     for r in classified)
    sources    = Counter(r.get("source")          for r in results)

    print(f"\n{'='*50}")
    print(f"Refactory Classification Summary")
    print(f"{'='*50}")
    print(f"Total submissions : {len(results)}")
    print(f"Classified (LLM)  : {len(classified)}")
    print(f"\nSurface errors    : {dict(surface)}")
    print(f"Cognitive causes  : {dict(cognitive)}")
    print(f"Bloom levels      : {dict(bloom)}")
    print(f"Sources           : {dict(sources)}")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Refactory dataset through code classifier")
    parser.add_argument("--max",      type=int, default=10,
                        help="Max submissions per question (default 10)")
    parser.add_argument("--question", type=str, default=None,
                        help="Run only this question (e.g. question_1)")
    parser.add_argument("--out",      type=str, default="outputs/refactory_results.json")
    args = parser.parse_args()

    backend = GroqBackend()
    run_classification(
        backend=backend,
        max_per_question=args.max,
        questions=[args.question] if args.question else None,
        output_path=args.out,
    )
