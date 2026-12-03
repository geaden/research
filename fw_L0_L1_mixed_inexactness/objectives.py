"""Objective functions for (L0, L1)-smooth optimization problems."""

import numpy as np
from common.objectives import Objective, LogisticRegression


class QuantumProcessTomographyObjective(Objective):
    r"""Non-convex rank-1 Burer-Monteiro objective for Quantum Process Tomography
    (Nandhan, Khademi, Silveti-Falls, arXiv:2605.25255; Quiroga & Kyrillidis, 2023).

    Minimizes over the Euclidean ball Q = {U \in \mathbb{C}^{4^{\tilde{n}} \times 1} : \|U\|_2 \le \tau}
    (identified with {x = (\operatorname{Re} U, \operatorname{Im} U) : \|x\|_2 \le \tau}):

        f(U) = \frac{1}{2} \sum_{s=1}^{24^{\tilde{n}}} \big(f_s - \mathcal{A}_s(U U^\dagger)\big)^2
               + \lambda \left\|\sum_{i, j} (U U^\dagger)_{ij} \tilde{A}_j^\dagger \tilde{A}_i
               - I_{2^{\tilde{n}}}\right\|_F^2.
    """

    def __init__(
        self,
        n_qubits: int = 2,
        lam: float = 0.05,
        noise_std: float = 0.01,
        seed: int = 42,
    ):
        assert n_qubits >= 1, "Number of qubits must be at least 1"
        assert lam >= 0.0, "Regularization weight must be non-negative"
        assert noise_std >= 0.0, "Measurement noise std must be non-negative"

        self.n_qubits = n_qubits
        self.d = 2 ** n_qubits
        self.num_basis = 4 ** n_qubits
        self.dim = 2 * self.num_basis
        self.lam = lam
        self.noise_std = noise_std

        i2 = np.eye(2, dtype=np.complex128)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        pauli1 = [i2, sx, -1.0j * sy, sz]

        basis = [np.array([[1.0 + 0.0j]])]
        for _ in range(n_qubits):
            basis = [np.kron(b, p) for b in basis for p in pauli1]
        self.basis = np.array(basis)

        ket0 = np.array([1.0, 0.0], dtype=np.complex128)
        ket1 = np.array([0.0, 1.0], dtype=np.complex128)
        ketp = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        keti = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
        ketm = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
        ketmi = np.array([1.0, -1.0j], dtype=np.complex128) / np.sqrt(2.0)
        states1 = [ket0, ket1, ketp, keti]
        meas1 = [ketp, ketm, keti, ketmi, ket0, ket1]

        states = [np.array([1.0 + 0.0j])]
        meas = [np.array([1.0 + 0.0j])]
        for _ in range(n_qubits):
            states = [np.kron(s, s1) for s in states for s1 in states1]
            meas = [np.kron(m, m1) for m in meas for m1 in meas1]

        self.num_measurements = len(states) * len(meas)
        w_mat = np.zeros((self.num_measurements, self.num_basis), dtype=np.complex128)
        idx = 0
        for psi in states:
            a_psi = np.einsum("mij,j->mi", self.basis, psi)
            for phi in meas:
                w_mat[idx, :] = a_psi @ phi.conj()
                idx += 1
        w_mat /= 3.0 ** (0.5 * n_qubits)
        self.W = w_mat

        rng = np.random.default_rng(seed)
        z_mat = rng.standard_normal((self.d, self.d)) + 1.0j * rng.standard_normal(
            (self.d, self.d)
        )
        q_u, r_u = np.linalg.qr(z_mat)
        q_u = q_u * (np.diag(r_u) / np.abs(np.diag(r_u)))
        self.target_unitary = q_u
        self.u_star = np.array(
            [np.trace(a_op.conj().T @ q_u) / self.d for a_op in self.basis]
        )
        clean_f = np.abs(self.W @ self.u_star) ** 2
        self.f_meas = clean_f + noise_std * rng.standard_normal(self.num_measurements)

    def smoothness_upper_bound(self, radius: float) -> tuple[float, float]:
        """Return an analytical valid pair (L0, L1) on the ball ||x||_2 <= radius."""
        w_norms2 = np.sum(np.abs(self.W) ** 2, axis=1)
        w_op2 = float(np.linalg.norm(self.W, 2) ** 2)
        h_zero = 2.0 * float(
            np.linalg.norm(
                self.W.conj().T @ (np.abs(self.f_meas)[:, None] * self.W), 2
            )
        ) + 4.0 * self.lam * self.d
        quad_coeff = 6.0 * float(np.max(w_norms2)) * w_op2 + 12.0 * self.lam * (
            self.d ** 2
        )
        l0 = h_zero + quad_coeff * (radius ** 2)
        return float(l0), 2.0

    def _to_complex(self, x: np.ndarray) -> np.ndarray:
        n_b = self.num_basis
        return x[:n_b] + 1.0j * x[n_b:]

    def _to_real(self, g_c: np.ndarray) -> np.ndarray:
        return np.concatenate([g_c.real, g_c.imag])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        u = self._to_complex(x)
        wu = self.W @ u
        res = np.abs(wu) ** 2 - self.f_meas
        f_val = 0.5 * float(np.dot(res, res))
        m_u = np.einsum("m,mij->ij", u, self.basis)
        tp_err = m_u.conj().T @ m_u - np.eye(self.d, dtype=np.complex128)
        h_val = float(np.vdot(tp_err, tp_err).real)
        return np.float64(f_val + self.lam * h_val)

    def grad(self, x: np.ndarray) -> np.ndarray:
        u = self._to_complex(x)
        wu = self.W @ u
        res = np.abs(wu) ** 2 - self.f_meas
        grad_f_c = 2.0 * (self.W.conj().T @ (res * wu))
        m_u = np.einsum("m,mij->ij", u, self.basis)
        tp_err = m_u.conj().T @ m_u - np.eye(self.d, dtype=np.complex128)
        k_mat = m_u @ tp_err
        grad_h_c = 4.0 * np.einsum("mji,ji->m", self.basis.conj(), k_mat)
        return self._to_real(grad_f_c + self.lam * grad_h_c)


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
        self.L0 = float(max(L0, np.max(np.abs(diag))))
        self.L1 = float(L1)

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


__all__ = [
    "Objective",
    "LogisticRegression",
    "QuantumProcessTomographyObjective",
    "NonconvexCubicObjective",
]
