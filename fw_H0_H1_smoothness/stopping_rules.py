"""Stopping rules for (H0, H1)-smooth Frank-Wolfe algorithms."""

from typing import Optional
import numpy as np


class DualGapStoppingRule:
    r"""Stopping rule based on the Frank-Wolfe duality gap G(x^k) = |<\nabla f(x^k), d^k>| <= \Delta.

    By convexity of f and the definition of s^k in argmin_{s in Q} <\nabla f(x^k), s>,
    one has 0 <= f(x^k) - f* <= <\nabla f(x^k), x^k - s^k> = |<\nabla f(x^k), d^k>| = G(x^k).
    If an optional lower bound f_low <= f* is also supplied, the quantity
    \Phi_k = min(G(x^k), f(x^k) - f_low) satisfies f(x^k) - f* <= \Phi_k <= G(x^k).
    """

    def __init__(self, tol: float, f_low: Optional[float] = None):
        self.tol = tol
        self.f_low = f_low

    def compute_metrics(
        self, f_val: float, grad: np.ndarray, d: np.ndarray
    ) -> dict[str, float]:
        """Compute dual gap G(x^k) = |<grad, d>| and optional lower-bound residual."""
        G_k = float(abs(np.dot(grad, d)))
        D_k = float(np.linalg.norm(d))
        M_k = float(np.linalg.norm(grad))
        if self.f_low is None:
            r_check = G_k
            phi_k = G_k
        else:
            r_check = max(0.0, float(f_val) - self.f_low)
            phi_k = min(G_k, r_check)
        return {
            "G": G_k,
            "r_check": r_check,
            "phi": phi_k,
            "D": D_k,
            "M": M_k,
        }

    def check(self, f_val: float, grad: np.ndarray, d: np.ndarray) -> bool:
        r"""Return True if \Phi_k <= tol."""
        metrics = self.compute_metrics(f_val, grad, d)
        return metrics["phi"] <= self.tol


# Backward-compatible alias
GapClippedStoppingRule = DualGapStoppingRule

