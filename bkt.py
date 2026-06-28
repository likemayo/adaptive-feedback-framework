"""
bkt.py
------
Bayesian Knowledge Tracing — pure Python implementation.

The BKT model (Corbett & Anderson 1994) tracks student knowledge as a
latent binary state (known / not-known) and updates it after each
observed response using Bayes' theorem.

Parameters
----------
p_init  : P(L_0)  — prior probability student knows the skill
p_transit: P(T)   — probability of learning at each opportunity
p_slip  : P(S)    — probability of answering incorrectly despite knowing
p_guess : P(G)    — probability of answering correctly without knowing

Update equations (per Corbett & Anderson 1994):
  After a correct response:
    P(L_n | correct) = P(L_{n-1}) * (1 - P(S))
                       ─────────────────────────────────────────────────────
                       P(L_{n-1}) * (1-P(S))  +  (1-P(L_{n-1})) * P(G)

  After an incorrect response:
    P(L_n | incorrect) = P(L_{n-1}) * P(S)
                         ─────────────────────────────────────────────────
                         P(L_{n-1}) * P(S)  +  (1-P(L_{n-1})) * (1-P(G))

  Learning update (applied after each observation):
    P(L_{n+1}) = P(L_n | obs) + (1 - P(L_n | obs)) * P(T)

Author: Yanlin Wu
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple
import math


# ─────────────────────────────────────────────
# Parameter container
# ─────────────────────────────────────────────

@dataclass
class BKTParams:
    p_init:    float = 0.3   # P(L_0)
    p_transit: float = 0.1   # P(T)
    p_slip:    float = 0.1   # P(S)
    p_guess:   float = 0.2   # P(G)

    def __post_init__(self):
        for name, val in [
            ("p_init",    self.p_init),
            ("p_transit", self.p_transit),
            ("p_slip",    self.p_slip),
            ("p_guess",   self.p_guess),
        ]:
            if not (0.0 < val < 1.0):
                raise ValueError(f"{name}={val} must be in (0, 1)")


# ─────────────────────────────────────────────
# Core BKT model
# ─────────────────────────────────────────────

class BKTModel:
    """
    Single-skill BKT model for one student.

    Usage::

        model = BKTModel(BKTParams(p_init=0.3, p_transit=0.1,
                                   p_slip=0.1, p_guess=0.2))
        p_known = model.update(correct=True)
        p_known = model.update(correct=False)
    """

    def __init__(self, params: BKTParams):
        self.params = params
        self.p_known: float = params.p_init
        self.history: List[Tuple[bool, float]] = []  # (correct, p_known_after)

    def update(self, correct: bool) -> float:
        """
        Observe one student response and return updated P(known).

        Args:
            correct: True if the student answered correctly.

        Returns:
            Updated P(known) after this observation.
        """
        p = self.p_known
        s, g, t = self.params.p_slip, self.params.p_guess, self.params.p_transit

        if correct:
            numerator = p * (1.0 - s)
            denominator = numerator + (1.0 - p) * g
        else:
            numerator = p * s
            denominator = numerator + (1.0 - p) * (1.0 - g)

        # Guard against numerical edge cases
        p_known_given_obs = numerator / denominator if denominator > 1e-10 else p

        # Apply learning transition
        self.p_known = p_known_given_obs + (1.0 - p_known_given_obs) * t
        self.history.append((correct, self.p_known))
        return self.p_known

    def predict_correct(self) -> float:
        """Expected probability of a correct next response."""
        p = self.p_known
        s, g = self.params.p_slip, self.params.p_guess
        return p * (1.0 - s) + (1.0 - p) * g

    def reset(self):
        self.p_known = self.params.p_init
        self.history.clear()


# ─────────────────────────────────────────────
# Batch inference over a student sequence
# ─────────────────────────────────────────────

def trace_student(
    responses: Sequence[bool],
    params: BKTParams,
) -> List[float]:
    """
    Run BKT over a sequence of binary responses for one student.

    Args:
        responses: Ordered list of True/False (correct/incorrect).
        params:    BKT parameters.

    Returns:
        List of P(known) values after each observation.
    """
    model = BKTModel(params)
    return [model.update(r) for r in responses]


# ─────────────────────────────────────────────
# Parameter fitting via EM (Expectation–Maximisation)
# ─────────────────────────────────────────────

def _log_likelihood(
    student_sequences: List[List[bool]],
    params: BKTParams,
) -> float:
    """Compute total log-likelihood of observed data given params."""
    total = 0.0
    for seq in student_sequences:
        model = BKTModel(params)
        for correct in seq:
            p_correct = model.predict_correct()
            prob = p_correct if correct else (1.0 - p_correct)
            prob = max(prob, 1e-10)  # avoid log(0)
            total += math.log(prob)
            model.update(correct)
    return total


def fit(
    student_sequences: List[List[bool]],
    n_restarts: int = 5,
    max_iter: int = 200,
    tol: float = 1e-4,
    seed: int = 42,
) -> BKTParams:
    """
    Fit BKT parameters via grid-search EM approximation.

    Uses multiple random restarts and hill-climbing over a coarse grid,
    which is standard for small BKT models (Pardos & Heffernan 2010).

    Args:
        student_sequences: List of response sequences (one per student).
        n_restarts:        Number of random starting points.
        max_iter:          Max EM iterations per restart.
        tol:               Convergence threshold on log-likelihood.
        seed:              Random seed for reproducibility.

    Returns:
        Best-fit BKTParams found.
    """
    import random
    rng = random.Random(seed)

    best_ll = -math.inf
    best_params = BKTParams()

    def _clamp(v: float) -> float:
        return max(0.05, min(0.95, v))

    for _ in range(n_restarts):
        # Random starting point
        params = BKTParams(
            p_init=rng.uniform(0.1, 0.5),
            p_transit=rng.uniform(0.05, 0.4),
            p_slip=rng.uniform(0.05, 0.3),
            p_guess=rng.uniform(0.1, 0.4),
        )

        prev_ll = -math.inf
        step = 0.05

        for _ in range(max_iter):
            ll = _log_likelihood(student_sequences, params)
            if abs(ll - prev_ll) < tol:
                break
            prev_ll = ll

            # Coordinate ascent: perturb each param and keep improvement
            for attr in ("p_init", "p_transit", "p_slip", "p_guess"):
                current = getattr(params, attr)
                best_local = ll
                best_val = current
                for delta in (-step, step):
                    candidate = _clamp(current + delta)
                    new_p = BKTParams(**{**params.__dict__, attr: candidate})
                    new_ll = _log_likelihood(student_sequences, new_p)
                    if new_ll > best_local:
                        best_local = new_ll
                        best_val = candidate
                object.__setattr__(params, attr, best_val)

        final_ll = _log_likelihood(student_sequences, params)
        if final_ll > best_ll:
            best_ll = final_ll
            best_params = params

    return best_params


# ─────────────────────────────────────────────
# Mastery threshold helper
# ─────────────────────────────────────────────

def opportunities_to_mastery(
    params: BKTParams,
    threshold: float = 0.95,
    max_steps: int = 50,
) -> int:
    """
    Simulate how many correct answers in a row are needed to cross
    the mastery threshold (i.e., best-case trajectory).

    Returns max_steps if threshold is never reached.
    """
    model = BKTModel(params)
    for i in range(1, max_steps + 1):
        model.update(correct=True)
        if model.p_known >= threshold:
            return i
    return max_steps


# ─────────────────────────────────────────────
# Quick demo
# ─────────────────────────────────────────────

if __name__ == "__main__":
    params = BKTParams(p_init=0.3, p_transit=0.1, p_slip=0.1, p_guess=0.2)
    responses = [True, False, True, True, True, False, True, True, True, True]

    history = trace_student(responses, params)
    print("BKT trace — P(known) after each response:")
    print(f"  {'#':<4} {'Response':<10} {'P(known)':<10}")
    print("  " + "─" * 28)
    for i, (resp, p) in enumerate(zip(responses, history), 1):
        print(f"  {i:<4} {'correct' if resp else 'wrong':<10} {p:.4f}")

    otm = opportunities_to_mastery(params, threshold=0.95)
    print(f"\nOpportunities to mastery (all correct, threshold=0.95): {otm}")
