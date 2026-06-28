"""
classifier.py
-------------
Three-layer error classification pipeline for programming education.

Framework layers:
  1. Surface Error   - IEEE 1044-2009 software anomaly classification
  2. Cognitive Cause - Zehetmeier et al. cognitive error taxonomy
  3. Bloom's Level   - Bloom's Taxonomy (cognitive domain)

Design: rule-based patterns run first (fast, deterministic, free).
If no rule matches, Gemini 1.5 Flash is called as fallback.

Author: Yanlin Wu
"""

import re
import os
import json
from dataclasses import dataclass, asdict
from typing import Optional

# ─────────────────────────────────────────────
# Data structure
# ─────────────────────────────────────────────

@dataclass
class ClassificationResult:
    surface_error:   str    # IEEE 1044-2009 category
    cognitive_cause: str    # Zehetmeier taxonomy
    bloom_level:     str    # Bloom's level
    reasoning:       str    # human-readable explanation
    source:          str    # 'rule-based' or 'llm'
    confidence:      float  # 1.0 for rules, model estimate for LLM

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────
# Layer definitions (vocabulary)
# ─────────────────────────────────────────────

# IEEE 1044-2009 software anomaly categories (adapted for student code)
SURFACE_ERRORS = {
    "syntax":    "Syntactic anomaly — code cannot be parsed",
    "runtime":   "Runtime anomaly — crashes during execution",
    "logical":   "Logical anomaly — runs but produces wrong output",
    "semantic":  "Semantic anomaly — valid syntax, wrong meaning",
    "type":      "Type anomaly — type mismatch or incompatibility",
    "resource":  "Resource anomaly — memory, I/O, or import failure",
}

# Zehetmeier et al. (2015) cognitive error taxonomy
COGNITIVE_CAUSES = {
    "misconception":      "Incorrect mental model of how the concept works",
    "slip":               "Knows the concept; careless execution error",
    "lack_of_knowledge":  "Concept not yet encountered or understood",
    "overload":           "Working memory exceeded; lost track of program state",
    "transfer_error":     "Applied rule from another language/domain incorrectly",
}

# Bloom's Taxonomy (cognitive domain, Anderson & Krathwohl 2001)
BLOOM_LEVELS = {
    "remember":   "Recall facts and basic concepts",
    "understand": "Explain ideas or concepts",
    "apply":      "Use information in new situations",
    "analyze":    "Draw connections among ideas",
    "evaluate":   "Justify a decision or course of action",
    "create":     "Produce new or original work",
}


# ─────────────────────────────────────────────
# Rule-based classifier
# ─────────────────────────────────────────────

# Each rule: (regex_pattern, surface_error, cognitive_cause, bloom_level, reasoning)
_RULES = [
    # ── Syntax errors ──────────────────────────────────────────────────────────
    (r"SyntaxError.*invalid syntax",
     "syntax", "slip", "remember",
     "Missing or misplaced token (comma, colon, parenthesis). "
     "Student knows the construct but made a transcription slip."),

    (r"SyntaxError.*EOL while scanning string literal",
     "syntax", "slip", "remember",
     "Unclosed string literal. Likely a missing closing quote."),

    (r"IndentationError|TabError",
     "syntax", "misconception", "understand",
     "Indentation error suggests a misconception about Python's "
     "block structure or inconsistent tab/space mixing."),

    (r"SyntaxError.*unexpected EOF",
     "syntax", "overload", "apply",
     "Unexpected end of file; student likely forgot to close a block "
     "or function body — a working-memory overload sign."),

    # ── Type errors ────────────────────────────────────────────────────────────
    (r"TypeError.*unsupported operand type",
     "type", "misconception", "understand",
     "Tried to apply an operator to incompatible types (e.g., int + str). "
     "Misconception about the type system."),

    (r"TypeError.*takes \d+ positional argument",
     "type", "slip", "apply",
     "Wrong number of arguments in function call. "
     "Student understands functions but made a counting slip."),

    (r"TypeError.*object is not (callable|subscriptable|iterable)",
     "type", "misconception", "understand",
     "Treated a non-callable/non-subscriptable object as one. "
     "Misconception about the object's type or interface."),

    (r"TypeError.*'NoneType'",
     "type", "misconception", "analyze",
     "Used the return value of a function that returns None. "
     "Student hasn't realised the function has no return statement."),

    # ── Name / attribute errors ────────────────────────────────────────────────
    (r"NameError.*name '(\w+)' is not defined",
     "semantic", "slip", "remember",
     "Referenced a variable before assignment or with a typo. "
     "Often a simple slip (case mismatch, misspelling)."),

    (r"AttributeError",
     "semantic", "misconception", "understand",
     "Called a method or attribute that doesn't exist on this type. "
     "Misconception about the object's API."),

    # ── Index / key errors ─────────────────────────────────────────────────────
    (r"IndexError.*list index out of range",
     "runtime", "misconception", "apply",
     "Off-by-one index access. Common misconception about "
     "zero-based indexing or loop boundary conditions."),

    (r"KeyError",
     "runtime", "lack_of_knowledge", "apply",
     "Accessed a dict key that doesn't exist. "
     "Student may not know to use .get() or to check membership first."),

    # ── Runtime errors ─────────────────────────────────────────────────────────
    (r"RecursionError|maximum recursion depth",
     "runtime", "overload", "analyze",
     "Missing or wrong base case in recursion. "
     "Student understands recursion conceptually but hasn't modelled "
     "the termination condition correctly."),

    (r"ZeroDivisionError",
     "runtime", "slip", "apply",
     "Division by zero. Student forgot to guard the denominator."),

    (r"ValueError.*invalid literal for int\(\)",
     "runtime", "misconception", "understand",
     "Tried to convert a non-numeric string to int. "
     "Misconception about int() conversion requirements."),

    # ── Import / resource errors ───────────────────────────────────────────────
    (r"ModuleNotFoundError|ImportError",
     "resource", "lack_of_knowledge", "remember",
     "Module not installed or wrong name. "
     "Student hasn't encountered this library or its install process."),

    (r"FileNotFoundError|IOError|OSError",
     "resource", "lack_of_knowledge", "apply",
     "File path incorrect or file doesn't exist. "
     "Student needs to learn path handling."),

    # ── Logic errors (inferred from test failure messages) ────────────────────
    (r"AssertionError|assert.*failed|expected.*got",
     "logical", "misconception", "analyze",
     "Program runs but produces wrong output. "
     "Likely a deeper algorithmic misconception."),

    # ── Transfer errors from other languages ──────────────────────────────────
    (r"SyntaxError.*Missing parentheses in call to 'print'",
     "syntax", "transfer_error", "remember",
     "Python 2 print-statement syntax used in Python 3. "
     "Transfer error from prior Python 2 experience."),

    (r"else without (if|matching)",
     "syntax", "transfer_error", "understand",
     "Dangling else — likely from a C/Java background where braces "
     "delimit blocks rather than indentation."),
]


def classify_rule_based(error_message: str) -> Optional[ClassificationResult]:
    """Return the first matching rule result, or None if no rule fires."""
    for pattern, surface, cognitive, bloom, reasoning in _RULES:
        if re.search(pattern, error_message, re.IGNORECASE):
            return ClassificationResult(
                surface_error=surface,
                cognitive_cause=cognitive,
                bloom_level=bloom,
                reasoning=reasoning,
                source="rule-based",
                confidence=1.0,
            )
    return None


# ─────────────────────────────────────────────
# LLM fallback (Gemini)
# ─────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an expert in programming education and error analysis.

Classify the given error message using EXACTLY these taxonomies:

surface_error (pick one): syntax | runtime | logical | semantic | type | resource
cognitive_cause (pick one): misconception | slip | lack_of_knowledge | overload | transfer_error
bloom_level (pick one): remember | understand | apply | analyze | evaluate | create
confidence: float 0.0-1.0

Definitions:
- surface_error: what kind of anomaly the error represents (IEEE 1044-2009)
- cognitive_cause: WHY the student made this error (Zehetmeier 2015)
- bloom_level: what Bloom level is required to fix this error (Anderson & Krathwohl 2001)

Respond ONLY with a JSON object:
{
  "surface_error": "...",
  "cognitive_cause": "...",
  "bloom_level": "...",
  "reasoning": "one or two sentence explanation",
  "confidence": 0.0
}"""


def classify_llm(error_message: str, api_key: Optional[str] = None) -> ClassificationResult:
    """Call Gemini 1.5 Flash to classify an error message."""
    try:
        import google.generativeai as genai
    except ImportError:
        raise ImportError(
            "google-generativeai not installed. Run: pip install google-generativeai"
        )

    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "Gemini API key required. Set GEMINI_API_KEY env var or pass api_key."
        )

    genai.configure(api_key=key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    prompt = f"{_SYSTEM_PROMPT}\n\nError message:\n{error_message}"
    response = model.generate_content(prompt)

    text = response.text.strip()
    # Strip markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    data = json.loads(text)
    return ClassificationResult(
        surface_error=data["surface_error"],
        cognitive_cause=data["cognitive_cause"],
        bloom_level=data["bloom_level"],
        reasoning=data.get("reasoning", ""),
        source="llm",
        confidence=float(data.get("confidence", 0.8)),
    )


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def classify(
    error_message: str,
    api_key: Optional[str] = None,
    llm_fallback: bool = True,
) -> ClassificationResult:
    """
    Classify a programming error message.

    Tries rule-based first; falls back to Gemini if no rule matches
    and llm_fallback=True.

    Args:
        error_message: The raw error string from the compiler/interpreter.
        api_key:       Gemini API key (or set GEMINI_API_KEY env var).
        llm_fallback:  Set False to return a default result instead of
                       calling the LLM (useful for offline / batch testing).

    Returns:
        ClassificationResult with all three taxonomy layers populated.
    """
    result = classify_rule_based(error_message)
    if result is not None:
        return result

    if llm_fallback:
        return classify_llm(error_message, api_key=api_key)

    # When LLM is disabled and no rule matched — return a low-confidence default
    return ClassificationResult(
        surface_error="logical",
        cognitive_cause="misconception",
        bloom_level="analyze",
        reasoning="No rule matched; LLM fallback disabled. Default assigned.",
        source="default",
        confidence=0.0,
    )


# ─────────────────────────────────────────────
# Quick demo
# ─────────────────────────────────────────────

if __name__ == "__main__":
    samples = [
        "SyntaxError: invalid syntax",
        "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
        "IndexError: list index out of range",
        "RecursionError: maximum recursion depth exceeded",
        "ModuleNotFoundError: No module named 'numpy'",
        "NameError: name 'x' is not defined",
        "IndentationError: unexpected indent",
        "ZeroDivisionError: division by zero",
        "AttributeError: 'list' object has no attribute 'push'",
    ]

    print(f"{'Error':<55} {'Surface':<10} {'Cognitive':<22} {'Bloom':<12} Src")
    print("─" * 115)
    for msg in samples:
        r = classify(msg, llm_fallback=False)
        print(f"{msg:<55} {r.surface_error:<10} {r.cognitive_cause:<22} {r.bloom_level:<12} {r.source}")
