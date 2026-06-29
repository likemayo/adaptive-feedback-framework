---
name: classify
description: Classify a Python error message through the three-layer taxonomy (surface / cognitive / bloom). Pass the error message as input.
---

When the user provides a Python error message, run it through the classifier and return a clean table showing all three layers.

Use `classify()` from `classifier.py` with `llm_fallback=False` for instant rule-based results.
If the user also provides the student's source code, use `classify_with_code()` from `code_classifier.py` instead.

Always show:
- Surface Error (IEEE 1044-2009)
- Cognitive Cause (Zehetmeier 2015)
- Bloom's Level (Anderson & Krathwohl 2001)
- Reasoning
- Source (rule-based / AST / LLM)
