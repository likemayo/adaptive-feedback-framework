"""
ast_analyzer.py
---------------
Extract diagnostic features from student Python code using the AST.

No external dependencies — uses only the Python standard library.

The features produced here are passed to the LLM as structured context,
so it can reason about WHY an error occurred rather than guessing from
the error message alone.

Author: Yanlin Wu
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import List, Optional, Set


# ─────────────────────────────────────────────
# Output dataclass
# ─────────────────────────────────────────────

@dataclass
class ASTFeatures:
    # Scope / name analysis
    defined_names:    List[str] = field(default_factory=list)  # all assigned names
    used_before_def:  List[str] = field(default_factory=list)  # used before assignment
    likely_typos:     List[str] = field(default_factory=list)  # names close to defined ones

    # Complexity signals
    max_nesting_depth: int = 0
    function_count:    int = 0
    loop_count:        int = 0
    line_count:        int = 0

    # Transfer-error signals (patterns from other languages)
    has_semicolons:    bool = False  # C/Java line endings
    has_curly_braces:  bool = False  # C/Java blocks
    has_null_keyword:  bool = False  # null instead of None

    # Context around the error line
    error_line_text:   Optional[str] = None
    surrounding_lines: List[str] = field(default_factory=list)  # ±3 lines

    # Parse success
    parse_error:       Optional[str] = None  # set if ast.parse failed

    def to_prompt_text(self) -> str:
        """Render features as a plain-English block for the LLM prompt."""
        lines = ["## Static analysis of student code"]

        if self.parse_error:
            lines.append(f"- Code could not be parsed: {self.parse_error}")
            if self.error_line_text:
                lines.append(f"- Error line: `{self.error_line_text.strip()}`")
            return "\n".join(lines)

        lines.append(f"- Total lines: {self.line_count}")
        lines.append(f"- Functions defined: {self.function_count}")
        lines.append(f"- Loops (for/while): {self.loop_count}")
        lines.append(f"- Max nesting depth: {self.max_nesting_depth}")

        if self.defined_names:
            lines.append(f"- Names assigned in code: {', '.join(self.defined_names[:15])}")

        if self.used_before_def:
            lines.append(f"- Names used before assignment: {', '.join(self.used_before_def)}")

        if self.likely_typos:
            lines.append(f"- Possible typos (close to defined names): {', '.join(self.likely_typos)}")

        if self.has_semicolons:
            lines.append("- Code uses semicolons at line endings (possible C/Java transfer)")
        if self.has_curly_braces:
            lines.append("- Code contains curly braces (possible C/Java transfer)")
        if self.has_null_keyword:
            lines.append("- Code uses 'null' keyword (possible Java/JS transfer)")

        if self.error_line_text:
            lines.append(f"- Error line content: `{self.error_line_text.strip()}`")

        if self.surrounding_lines:
            lines.append("- Surrounding lines:")
            for ln in self.surrounding_lines:
                lines.append(f"    {ln}")

        return "\n".join(lines)


# ─────────────────────────────────────────────
# Levenshtein distance (for typo detection)
# ─────────────────────────────────────────────

def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


# ─────────────────────────────────────────────
# AST visitors
# ─────────────────────────────────────────────

class _NameCollector(ast.NodeVisitor):
    """Collect all Name nodes that are Store (assigned) vs Load (used)."""

    def __init__(self):
        self.assigned: Set[str] = set()
        self.used: List[str] = []

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Store):
            self.assigned.add(node.id)
        elif isinstance(node.ctx, ast.Load):
            self.used.append(node.id)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        # Parameters count as assigned
        for arg in node.args.args:
            self.assigned.add(arg.arg)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef


class _NestingDepth(ast.NodeVisitor):
    """Track maximum syntactic nesting depth."""

    def __init__(self):
        self.max_depth = 0
        self._depth = 0

    def _enter(self, node):
        self._depth += 1
        self.max_depth = max(self.max_depth, self._depth)
        self.generic_visit(node)
        self._depth -= 1

    visit_If = visit_For = visit_While = visit_With = _enter
    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _enter
    visit_Try = _enter


class _CountVisitor(ast.NodeVisitor):
    def __init__(self):
        self.functions = 0
        self.loops = 0

    def visit_FunctionDef(self, node):
        self.functions += 1
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_For(self, node):
        self.loops += 1
        self.generic_visit(node)

    def visit_While(self, node):
        self.loops += 1
        self.generic_visit(node)


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def analyze(
    code: str,
    error_line: Optional[int] = None,
    error_name: Optional[str] = None,
) -> ASTFeatures:
    """
    Extract diagnostic features from student code.

    Args:
        code:        Full source code string.
        error_line:  1-based line number where the error occurred (optional).
        error_name:  The undefined/problematic name from the error message (optional).
                     E.g. for "NameError: name 'x' is not defined", pass "x".

    Returns:
        ASTFeatures with all extracted signals populated.
    """
    features = ASTFeatures()
    source_lines = code.splitlines()
    features.line_count = len(source_lines)

    # ── Error line context ───────────────────────────────────────
    if error_line is not None and 1 <= error_line <= len(source_lines):
        features.error_line_text = source_lines[error_line - 1]
        start = max(0, error_line - 4)
        end   = min(len(source_lines), error_line + 3)
        features.surrounding_lines = [
            f"{'>>>' if i + 1 == error_line else '   '} {i+1:3}: {source_lines[i]}"
            for i in range(start, end)
        ]

    # ── Transfer-error signals (raw text scan) ───────────────────
    features.has_semicolons  = bool(re.search(r";\s*$", code, re.MULTILINE))
    features.has_curly_braces = "{" in code or "}" in code
    features.has_null_keyword = bool(re.search(r"\bnull\b", code))

    # ── AST parse ────────────────────────────────────────────────
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        features.parse_error = str(e)
        return features

    # ── Name analysis ────────────────────────────────────────────
    nc = _NameCollector()
    nc.visit(tree)
    features.defined_names = sorted(nc.assigned)

    # Names used before they appear in an assignment (simple heuristic)
    assigned_so_far: Set[str] = set()
    used_before: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned_so_far.add(target.id)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in assigned_so_far and node.id not in dir(__builtins__):
                used_before.append(node.id)
    features.used_before_def = list(dict.fromkeys(used_before))  # deduplicate, preserve order

    # Typo detection: is the error name close (edit distance ≤ 2) to a defined name?
    if error_name and error_name not in nc.assigned:
        for name in nc.assigned:
            if _levenshtein(error_name, name) <= 2 and name != error_name:
                features.likely_typos.append(f"'{error_name}' ≈ '{name}'")

    # ── Complexity ───────────────────────────────────────────────
    depth_v = _NestingDepth()
    depth_v.visit(tree)
    features.max_nesting_depth = depth_v.max_depth

    count_v = _CountVisitor()
    count_v.visit(tree)
    features.function_count = count_v.functions
    features.loop_count     = count_v.loops

    return features
