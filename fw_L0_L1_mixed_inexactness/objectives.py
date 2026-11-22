"""Objective functions for (L0, L1)-smooth optimization problems."""

import numpy as np
from common.objectives import Objective, LogisticRegression


class NonconvexCubicObjective(Objective):
    r"""Non-convex (L0, L1)-smooth objective function on a bounded domain.

    Minimizes:
        f(x) = \frac{1}{2}\langle Q (x - c), x - c \rangle + \frac{L_1}{6}\|x - c\|_2^3,

    where Q = \mathrm{diag}(q_1, \dots, q_n) is an indefinite diagonal matrix
    with negative and positive eigenvalues, and c \in \mathbb{R}^n is a shift.

    The Hessian satisfies:
        \nabla^2 f(x) = Q + \frac{L_1}{2}\left(\|x - c\| I + \frac{(x - c)(x - c)^\top}{\|x - c\|}\right),
    so \|\nabla^2 f(x)\|_2 \le \|Q\|_2 + L_1\|x - c\|_2, which is (L_0, L_1)-smooth
    on the bounded feasible set Q with strictly negative curvature directions.
    """

    def __init__(
        self,
        dim: int = 50,
        L0: float = 1.5,
        L1: float = 2.0,
        neg_curv: float = 0.6,
        shift_scale: float = 0.25,
        seed: int = 42,
    ):
        assert dim >= 2, "Dimension must be at least 2"
        assert L0 >= 0, "L0 must be non-negative"
        assert L1 >= 0, "L1 must be non-negative"

        rng = np.random.default_rng(seed)
        self.dim = dim
        self.L0 = L0
        self.L1 = L1
        self.neg_curv = neg_curv

        half = dim // 2
        neg_eigs = -rng.uniform(0.5 * neg_curv, neg_curv, size=half)
        pos_eigs = rng.uniform(0.2 * L0, 0.8 * L0, size=dim - half)
        diag = np.concatenate([neg_eigs, pos_eigs])
        rng.shuffle(diag)
        self.diag_Q = diag

        raw_shift = rng.standard_normal(dim)
        self.center = shift_scale * raw_shift / np.linalg.norm(raw_shift)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate objective function f(x)."""
        diff = x - self.center
        norm_diff = float(np.linalg.norm(diff))
        quad = 0.5 * float(np.dot(self.diag_Q * diff, diff))
        cubic = (self.L1 / 6.0) * (norm_diff ** 3)
        return np.float64(quad + cubic)

    def grad(self, x: np.ndarray) -> np.ndarray:
        """Compute exact gradient ∇f(x)."""
        diff = x - self.center
        norm_diff = float(np.linalg.norm(diff))
        return self.diag_Q * diff + 0.5 * self.L1 * norm_diff * diff

    def __doc__(self) -> str:
        return (
            r"$f(x) = \frac{1}{2}\langle Q(x - c), x - c\rangle"
            r" + \frac{L_1}{6}\|x - c\|_2^3$"
        )


__all__ = ["Objective", "LogisticRegression", "NonconvexCubicObjective"]
