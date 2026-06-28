"""
code_classifier.py
------------------
Full code-aware three-layer error classification pipeline.

Unlike classifier.py (which operates on the error message alone),
this module reads the student's actual source code to determine WHY
the error occurred — not just what type of error it is.

Pipeline
--------
  Step 1 — Surface error
      Rule-based regex on the error message (fast, free, deterministic).
      Same approach as classifier.py; error message is sufficient here.

  Step 2 — AST analysis
      Parse the student code with Python's built-in ast module.
      Extract: defined names, scope violations, typos, complexity,
      transfer-error signals, and the lines surrounding the error.

  Step 3 — LLM classification
      Send code + error + AST features to the LLM.
      The LLM determines cognitive_cause and bloom_level based on
      what the code actually shows, not just the error string.

Usage
-----
    from code_classifier import classify_with_code
    from llm_backends import OllamaBackend

    result = classify_with_code(
        student_code  = open("student.py").read(),
        error_message = "NameError: name 'scroe' is not defined",
        line_number   = 12,
        backend       = OllamaBackend("llama3"),
    )
    print(result.cognitive_cause)  # 'slip' — typo detected in AST

Author: Yanlin Wu
"""

from __future__ import annotations

import re
import json
from typing import Optional

from classifier import ClassificationResult, classify_rule_based
from ast_analyzer import analyze, ASTFeatures
from llm_backends import LLMBackend, auto_backend


# ─────────────────────────────────────────────
# LLM prompt
# ─────────────────────────────────────────────

_PROMPT_TEMPLATE = """\
You are an expert in programming education. Your job is to classify \
a student's programming error using two specific taxonomies.

You will receive:
- The student's full source code
- The error message they received
- The line number where the error occurred
- Static analysis features extracted from the code

Your task: determine the COGNITIVE CAUSE and BLOOM'S LEVEL only.
The surface error type has already been determined separately.

## Taxonomies

cognitive_cause (pick exactly one):
  misconception     — student has an incorrect mental model of how this works
  slip              — student knows the concept but made a careless mistake
  lack_of_knowledge — student has not encountered this concept yet
  overload          — student lost track of program state (code is complex/long)
  transfer_error    — student applied rules from another language incorrectly

bloom_level (pick exactly one):
  remember    — student needs to recall a fact or syntax rule
  understand  — student needs to understand how a concept works
  apply       — student needs to use a concept correctly in context
  analyze     — student needs to trace through logic or identify a subtle issue
  evaluate    — student needs to judge between approaches
  create      — student needs to design or restructure their solution

## Student submission

### Error message
{error_message}

### Source code (line {line_number} marked with >>>)
```python
{code_with_marker}
```

{ast_features}

## Instructions

Reason step by step about WHY the student made this error based on \
what you see in their code. Then respond with ONLY this JSON:

{{
  "cognitive_cause": "...",
  "bloom_level": "...",
  "reasoning": "2-3 sentences explaining what the code reveals about the student's understanding",
  "confidence": 0.0
}}
"""


def _build_prompt(
    student_code:  str,
    error_message: str,
    line_number:   Optional[int],
    features:      ASTFeatures,
) -> str:
    # Mark the error line in the code listing
    lines = student_code.splitlines()
    marked_lines = []
    for i, line in enumerate(lines, 1):
        prefix = ">>>" if i == line_number else "   "
        marked_lines.append(f"{prefix} {i:4}: {line}")
    code_with_marker = "\n".join(marked_lines)

    return _PROMPT_TEMPLATE.format(
        error_message=error_message,
        line_number=line_number or "unknown",
        code_with_marker=code_with_marker,
        ast_features=features.to_prompt_text(),
    )


def _parse_llm_response(text: str) -> dict:
    """Extract the JSON block from the LLM response."""
    text = text.strip()
    # Strip markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Find first JSON object in the response
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in LLM response:\n{text}")
    return json.loads(match.group())


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def classify_with_code(
    student_code:  str,
    error_message: str,
    line_number:   Optional[int] = None,
    backend:       Optional[LLMBackend] = None,
) -> ClassificationResult:
    """
    Classify a student error using the full code context.

    Args:
        student_code:  The complete source file as a string.
        error_message: The raw error/traceback string.
        line_number:   1-based line number where the error occurred.
                       Parsed from the traceback if not provided.
        backend:       LLM backend to use. Defaults to auto_backend()
                       which picks Ollama → Groq → Gemini in order.

    Returns:
        ClassificationResult with all three layers populated.
        source will be 'code-aware-llm' or 'code-aware-rule' (if the
        LLM step is bypassed by a high-confidence AST signal).
    """
    # ── Step 1: surface error (rule-based, error message only) ───
    rule_result = classify_rule_based(error_message)
    surface_error = rule_result.surface_error if rule_result else "logical"

    # ── Step 2: AST analysis ─────────────────────────────────────
    error_name = _extract_error_name(error_message)
    line_number = line_number or _extract_line_number(error_message)
    features = analyze(student_code, error_line=line_number, error_name=error_name)

    # ── Fast path: high-confidence AST signals ───────────────────
    # If AST alone can determine cognitive cause with high confidence,
    # skip the LLM call entirely.
    fast_result = _try_ast_fast_path(features, error_message, surface_error)
    if fast_result is not None:
        return fast_result

    # ── Step 3: LLM with full context ────────────────────────────
    # Backend is resolved here so the fast path never triggers an API call.
    if backend is None:
        backend = auto_backend()

    prompt = _build_prompt(student_code, error_message, line_number, features)
    raw = backend.complete(prompt)
    data = _parse_llm_response(raw)

    return ClassificationResult(
        surface_error=surface_error,
        cognitive_cause=data["cognitive_cause"],
        bloom_level=data["bloom_level"],
        reasoning=data.get("reasoning", ""),
        source=f"code-aware-llm ({backend.name})",
        confidence=float(data.get("confidence", 0.8)),
    )


# ─────────────────────────────────────────────
# AST fast-path (no LLM needed)
# ─────────────────────────────────────────────

def _try_ast_fast_path(
    features:      ASTFeatures,
    error_message: str,
    surface_error: str,
) -> Optional[ClassificationResult]:
    """
    Return a result without calling the LLM when AST signals are unambiguous.
    Returns None to fall through to the LLM.
    """
    # Definite typo: error name is ≤2 edits from a defined name
    if features.likely_typos:
        return ClassificationResult(
            surface_error=surface_error,
            cognitive_cause="slip",
            bloom_level="remember",
            reasoning=(
                f"AST analysis found a likely typo: {features.likely_typos[0]}. "
                "The variable exists but was referenced with a misspelling."
            ),
            source="code-aware-ast",
            confidence=0.95,
        )

    # Transfer error: code has clear markers from another language
    transfer_signals = []
    if features.has_curly_braces:
        transfer_signals.append("curly braces")
    if features.has_semicolons:
        transfer_signals.append("semicolon line endings")
    if features.has_null_keyword:
        transfer_signals.append("'null' keyword")

    if transfer_signals and surface_error == "syntax":
        return ClassificationResult(
            surface_error=surface_error,
            cognitive_cause="transfer_error",
            bloom_level="understand",
            reasoning=(
                f"Code contains {', '.join(transfer_signals)}, suggesting the student "
                "is applying syntax rules from another language (C/Java/JavaScript)."
            ),
            source="code-aware-ast",
            confidence=0.90,
        )

    # Overload: high complexity at the error site
    if features.max_nesting_depth >= 4 and features.line_count >= 40:
        return ClassificationResult(
            surface_error=surface_error,
            cognitive_cause="overload",
            bloom_level="analyze",
            reasoning=(
                f"Code has {features.line_count} lines and a nesting depth of "
                f"{features.max_nesting_depth}, suggesting the student lost track "
                "of program state in a complex function."
            ),
            source="code-aware-ast",
            confidence=0.80,
        )

    return None  # fall through to LLM


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _extract_error_name(error_message: str) -> Optional[str]:
    """Pull the problematic name out of NameError / AttributeError messages."""
    m = re.search(r"name '(\w+)' is not defined", error_message)
    if m:
        return m.group(1)
    m = re.search(r"has no attribute '(\w+)'", error_message)
    if m:
        return m.group(1)
    return None


def _extract_line_number(error_message: str) -> Optional[int]:
    """Extract line number from a Python traceback string."""
    m = re.search(r"line (\d+)", error_message)
    return int(m.group(1)) if m else None


# ─────────────────────────────────────────────
# Quick demo (no LLM needed — uses AST fast path)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Example 1: typo — AST fast path fires, no LLM call
    code_typo = """\
def calculate_average(numbers):
    total = 0
    for num in numbers:
        total += num
    average = total / len(numbers)
    return averege  # typo: averege instead of average
"""
    error_typo = "NameError: name 'averege' is not defined"

    result = classify_with_code(
        student_code=code_typo,
        error_message=error_typo,
        line_number=6,
        backend=None,  # will try auto_backend(); falls through to fast path first
    )
    print("Example 1 — Typo (AST fast path)")
    print(f"  Surface  : {result.surface_error}")
    print(f"  Cognitive: {result.cognitive_cause}")
    print(f"  Bloom    : {result.bloom_level}")
    print(f"  Source   : {result.source}")
    print(f"  Reasoning: {result.reasoning}")
    print()

    # Example 2: transfer error — curly braces in Python code
    code_transfer = """\
def greet(name) {
    print("Hello, " + name)
}
"""
    error_transfer = "SyntaxError: invalid syntax"

    result2 = classify_with_code(
        student_code=code_transfer,
        error_message=error_transfer,
        line_number=1,
        backend=None,
    )
    print("Example 2 — Transfer error (AST fast path)")
    print(f"  Surface  : {result2.surface_error}")
    print(f"  Cognitive: {result2.cognitive_cause}")
    print(f"  Bloom    : {result2.bloom_level}")
    print(f"  Source   : {result2.source}")
    print(f"  Reasoning: {result2.reasoning}")
