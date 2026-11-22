"""Stopping rules and gap computation for Frank-Wolfe with mixed inexactness."""

import numpy as np


class InexactDualGapStoppingRule:
    r"""Stopping rule and gap evaluator for mixed inexact oracle.

    Computes the oracle gap \widehat{G}(x^k) = -\langle \hat{g}_k, d_k \rangle,
    the inexactness bound \varepsilon_k = (\alpha \|\hat{g}_k\| + \delta)/(1 - \alpha),
    and the inexact duality gap:
        \widetilde{G}(x^k) = \widehat{G}(x^k) - \varepsilon_k \|d_k\|.

    Stops when \widetilde{G}(x^k) \le \Delta (where \Delta = tol).
    """

    def __init__(self, tol: float, alpha: float, delta: float):
        assert 0.0 <= alpha < 1.0, f"Alpha must be in [0, 1), got {alpha}"
        assert delta >= 0.0, f"Delta must be non-negative, got {delta}"
        self.tol = tol
        self.alpha = alpha
        self.delta = delta

    def compute_inexact_gap(
        self, g_hat: np.ndarray, d: np.ndarray
    ) -> dict[str, float]:
        """Compute inexact dual gap and related quantities."""
        M_k = float(np.linalg.norm(g_hat))
        D_k = float(np.linalg.norm(d))
        hat_G_k = float(-np.dot(g_hat, d))
        noise_bound = (self.alpha * M_k + self.delta) / (1.0 - self.alpha)
        tilde_G_k = hat_G_k - noise_bound * D_k
        return {
            "tilde_G": tilde_G_k,
            "hat_G": hat_G_k,
            "M": M_k,
            "D": D_k,
            "noise_bound": noise_bound,
        }

    def check(self, g_hat: np.ndarray, d: np.ndarray, **kwargs) -> bool:
        r"""Check if \widetilde{G}(x^k) <= tol."""
        info = self.compute_inexact_gap(g_hat, d)
        return info["tilde_G"] <= self.tol
