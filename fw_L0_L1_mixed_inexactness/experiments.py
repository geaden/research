"""Experiments for Frank-Wolfe with mixed gradient inexactness and
(L0, L1)-smoothness in convex and non-convex settings.

Produced figures (PGF, ``images/`` directory):
    * ``exp1_convex.pgf`` -- convex case: logistic regression on the unit l2-ball
      comparing Algorithm 1 (certified fixed constants and automatic selection of
      local constants) with classical Frank-Wolfe (step 2/(k+2)) under mixed
      gradient inexactness, alongside the influence of the absolute error parameter
      delta.
    * ``exp2_nonconvex.pgf`` -- non-convex case: rank-1 Burer-Monteiro quantum
      process tomography (QPT) problem on the Euclidean ball (Nandhan et al.,
      arXiv:2605.25255; Quiroga & Kyrillidis, 2023) comparing automatic step-size
      selection with classical Frank-Wolfe (step 2/(k+2)) in terms of the minimum
      duality gap min_{0 <= j < k} G(x_j) and objective value f(x_k).
"""

import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from common.math_utils import non_singular_matrix
from common.objectives import Objective, LogisticRegression
from common.oracles.lmo import LMO, L2BallLMO
from common.plot_utils import preamble, do_show_plot
from common.utils import log

try:
    from .objectives import QuantumProcessTomographyObjective
    from .oracles import MixedInexactOracle, MixedInexactObjectiveWrapper
    from .algorithms import (
        ProposedMixedInexactFW,
        AdaptiveMixedInexactFW,
        ClassicalMixedInexactFW,
    )
    from .stopping_rules import InexactDualGapStoppingRule
except ImportError:
    from objectives import QuantumProcessTomographyObjective
    from oracles import MixedInexactOracle, MixedInexactObjectiveWrapper
    from algorithms import (
        ProposedMixedInexactFW,
        AdaptiveMixedInexactFW,
        ClassicalMixedInexactFW,
    )
    from stopping_rules import InexactDualGapStoppingRule


_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
_FIGSIZE = (14, 5.5)
_DPI = 100
_FLOOR = 1e-10


@dataclass
class ExperimentConfig:
    """Configuration of the experiments."""

    n: int = 100  # convex problem dimension (= number of samples)
    alpha: float = 5e-3  # relative inexactness
    delta: float = 5e-4  # absolute inexactness
    radius: float = 1.0  # radius of the l2-ball for convex problem (D = 2 * radius)
    max_iter_convex: int = 300
    max_iter_nonconvex: int = 400
    qpt_qubits: int = 2
    qpt_radius: float = 2.0  # radius tau of QPT ball (D = 2 * tau = 4)
    qpt_lam: float = 0.05
    qpt_noise_std: float = 0.01
    seed: int = 42


@dataclass
class ConvexProblem:
    """Convex logistic regression problem on the l2-ball."""

    obj: Objective
    lmo: LMO
    project: Callable[[np.ndarray], np.ndarray]
    x0: np.ndarray
    L0: float
    L1: float
    L: float
    D: float
    f_star: float = field(default=np.nan)
    f_star_gap: float = field(default=np.nan)


@dataclass
class NonconvexProblem:
    """Non-convex rank-1 Burer-Monteiro QPT problem on the Euclidean ball."""

    obj: QuantumProcessTomographyObjective
    lmo: LMO
    x0: np.ndarray
    L0: float
    L1: float
    D: float


@dataclass
class Curve:
    """Trajectory of a single algorithm run."""

    label: str
    f_vals: list[float]
    residuals: list[float]
    exact_gaps: list[float]
    min_exact_gaps: list[float]
    tilde_gaps: list[float]
    steps: list[float]
    eps_max: float = 0.0
    M_max: float = 0.0
    stopped_at: Optional[int] = None


def _logreg_data(config: ExperimentConfig) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config.seed)
    A_raw = non_singular_matrix(
        config.n, 0.75, 1.0, -1.0, 1.0, rng
    ).astype(np.float64)
    w_true = rng.normal(size=config.n)
    y = np.where(A_raw @ w_true >= 0.0, 1.0, -1.0)
    ones = np.ones(config.n)
    u = ones - (np.dot(ones, y) / config.n) * y
    scale = 2.0 if config.n >= 50 else 1.0
    A = scale * (A_raw + 0.25 * np.outer(u, ones))
    return A, y


def _smoothness_constants(A: np.ndarray) -> tuple[float, float, float]:
    """Return certified valid pair (L0, L1, L) for logistic regression.

    Since ||nabla^2 f(x)||_2 <= L := ||A||_2^2 / (4 m) globally, setting L0 = L
    and L1 = max_i ||a_i||_2 guarantees ||nabla^2 f(x)||_2 <= L0 + L1 ||nabla f(x)||_2
    at every point x in R^n.
    """
    m = A.shape[0]
    row_norms = np.linalg.norm(A, axis=1)
    L1 = float(row_norms.max())
    L = float(np.linalg.norm(A, 2) ** 2 / (4 * m))
    L0 = L
    return L0, L1, L


def _project_l2_ball(radius: float) -> Callable[[np.ndarray], np.ndarray]:
    def project(x: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(x))
        return x if nrm <= radius else x * (radius / nrm)

    return project


def _exact_gap(obj: Objective, lmo: LMO, x: np.ndarray) -> float:
    grad = obj.grad(x)
    s = lmo(grad)
    return float(np.dot(grad, x - s))


def _reference_optimum(
    problem: ConvexProblem, iterations: int = 30_000
) -> tuple[float, float]:
    """Compute reference optimal value f* via FISTA and its exact FW gap certificate."""
    x = problem.x0.copy()
    z = x.copy()
    t = 1.0
    step = 1.0 / problem.L
    for _ in range(iterations):
        x_next = problem.project(z - step * problem.obj.grad(z))
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x_next + (t - 1.0) / t_next * (x_next - x)
        x, t = x_next, t_next
    f_val = float(problem.obj(x))
    gap_cert = _exact_gap(problem.obj, problem.lmo, x)
    return f_val, gap_cert


def setup_convex_problem(config: ExperimentConfig) -> ConvexProblem:
    """Build the convex logistic regression problem on the unit l2-ball."""
    A, y = _logreg_data(config)
    L0, L1, L = _smoothness_constants(A)
    dim = A.shape[1]
    problem = ConvexProblem(
        obj=LogisticRegression(A, y),
        lmo=L2BallLMO(radius=config.radius),
        project=_project_l2_ball(config.radius),
        x0=np.zeros(dim),
        L0=L0,
        L1=L1,
        L=L,
        D=2.0 * config.radius,
    )
    problem.f_star, problem.f_star_gap = _reference_optimum(problem)
    return problem


def setup_nonconvex_problem(config: ExperimentConfig) -> NonconvexProblem:
    """Build the non-convex rank-1 Burer-Monteiro QPT problem (arXiv:2605.25255)."""
    obj = QuantumProcessTomographyObjective(
        n_qubits=config.qpt_qubits,
        lam=config.qpt_lam,
        noise_std=config.qpt_noise_std,
        seed=config.seed,
    )
    l0, l1 = obj.smoothness_upper_bound(config.qpt_radius)
    rng = np.random.default_rng(config.seed + 10)
    x0_raw = rng.standard_normal(obj.dim)
    x0 = 0.8 * config.qpt_radius * x0_raw / np.linalg.norm(x0_raw)
    return NonconvexProblem(
        obj=obj,
        lmo=L2BallLMO(radius=config.qpt_radius),
        x0=x0,
        L0=l0,
        L1=l1,
        D=2.0 * config.qpt_radius,
    )


def _build_curve(
    label: str,
    algorithm,
    obj: Objective,
    lmo: LMO,
    f_star: float = 0.0,
) -> Curve:
    f_vals = [float(obj(x)) for x in algorithm.history]
    residuals = [max(_FLOOR, fv - f_star) for fv in f_vals]
    exact_gaps = [max(_FLOOR, _exact_gap(obj, lmo, x)) for x in algorithm.history[:-1]]
    min_exact_gaps: list[float] = []
    for g in exact_gaps:
        if not min_exact_gaps:
            min_exact_gaps.append(g)
        else:
            min_exact_gaps.append(min(min_exact_gaps[-1], g))
    tilde_gaps = [info["tilde_G"] for info in algorithm.gap_history]
    eps_max = max(
        (info["noise_bound"] for info in algorithm.gap_history), default=0.0
    )
    m_max = max((info["M"] for info in algorithm.gap_history), default=0.0)
    return Curve(
        label=label,
        f_vals=f_vals,
        residuals=residuals,
        exact_gaps=exact_gaps,
        min_exact_gaps=min_exact_gaps,
        tilde_gaps=tilde_gaps,
        steps=list(algorithm.step_history),
        eps_max=eps_max,
        M_max=m_max,
        stopped_at=algorithm.stopped_at,
    )


def run_proposed(
    obj: Objective,
    lmo: LMO,
    x0: np.ndarray,
    L0: float,
    L1: float,
    oracle: MixedInexactOracle,
    max_iter: int,
    label: str,
    f_star: float = 0.0,
    adaptive: bool = False,
) -> Curve:
    """Run Algorithm 1 (with fixed certified constants or automatic local selection)."""
    params = oracle.parameters
    stopping_rule = InexactDualGapStoppingRule(
        tol=0.0, alpha=params["alpha"], delta=params["delta"]
    )
    algo_cls = AdaptiveMixedInexactFW if adaptive else ProposedMixedInexactFW
    algorithm = algo_cls(
        obj=MixedInexactObjectiveWrapper(obj, oracle),
        lmo=lmo,
        L0=L0,
        L1=L1,
        stopping_rule=stopping_rule,
        max_iter=max_iter,
        stop_on_rule=False,
    )
    algorithm.run(x0)
    return _build_curve(label, algorithm, obj, lmo, f_star=f_star)


def run_classical(
    obj: Objective,
    lmo: LMO,
    x0: np.ndarray,
    oracle: MixedInexactOracle,
    max_iter: int,
    label: str,
    f_star: float = 0.0,
) -> Curve:
    """Run classical Frank-Wolfe with step size h_k = 2 / (k + 2)."""
    params = oracle.parameters
    stopping_rule = InexactDualGapStoppingRule(
        tol=0.0, alpha=params["alpha"], delta=params["delta"]
    )
    algorithm = ClassicalMixedInexactFW(
        obj=MixedInexactObjectiveWrapper(obj, oracle),
        lmo=lmo,
        alpha=params["alpha"],
        delta=params["delta"],
        max_iter=max_iter,
        stopping_rule=stopping_rule,
    )
    algorithm.run(x0)
    return _build_curve(label, algorithm, obj, lmo, f_star=f_star)


def _style(i: int) -> dict:
    return {
        "color": _COLORS[i % len(_COLORS)],
        "linestyle": _LINESTYLES[i % len(_LINESTYLES)],
        "linewidth": 1.8,
    }


def _figure_name(n: int) -> str:
    names = {1: "exp1_convex.pgf", 2: "exp2_nonconvex.pgf"}
    return names.get(n, f"exp{n}.pgf")


def _save(filename: str, interactive: bool, verbose: bool) -> None:
    module_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(module_dir, "images"), exist_ok=True)
    original_dir = os.getcwd()
    try:
        os.chdir(module_dir)
        plt.tight_layout()
        do_show_plot(
            filename=filename,
            show_plot=True,
            interactive=interactive,
            should_draw=not interactive,
        )
        log(f"Saved images/{filename}", verbose=verbose)
    finally:
        os.chdir(original_dir)
    plt.close("all")


def experiment_convex(
    problem: ConvexProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> tuple[list[Curve], list[Curve]]:
    """Experiment 1: Convex case -- proposed (auto & fixed) vs classical FW and delta."""
    log("Experiment 1: convex logistic regression on the l2-ball", verbose=verbose)

    oracle_auto = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed),
    )
    oracle_fixed = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed + 100),
    )
    oracle_class = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed + 1),
    )

    curve_auto = run_proposed(
        problem.obj,
        problem.lmo,
        problem.x0,
        problem.L0,
        problem.L1,
        oracle_auto,
        config.max_iter_convex,
        r"Автоподбор $(L_{0,k},L_{1,k})$",
        f_star=problem.f_star,
        adaptive=True,
    )
    curve_fixed = run_proposed(
        problem.obj,
        problem.lmo,
        problem.x0,
        problem.L0,
        problem.L1,
        oracle_fixed,
        config.max_iter_convex,
        r"Алгоритм~1, фикс. $(L_0,L_1)$",
        f_star=problem.f_star,
        adaptive=False,
    )
    curve_class = run_classical(
        problem.obj,
        problem.lmo,
        problem.x0,
        oracle_class,
        config.max_iter_convex,
        r"FW, шаг $\frac{2}{k+2}$",
        f_star=problem.f_star,
    )
    pair_curves = [curve_auto, curve_fixed, curve_class]

    deltas = [0.0, 2e-3, 1.5e-2, 4e-2]
    delta_curves = []
    for idx_d, delta in enumerate(deltas):
        oracle_d = MixedInexactOracle(
            obj=problem.obj,
            alpha=config.alpha,
            delta=delta,
            rng=np.random.default_rng(config.seed + 200 + idx_d),
        )
        delta_curves.append(
            run_proposed(
                problem.obj,
                problem.lmo,
                problem.x0,
                problem.L0,
                problem.L1,
                oracle_d,
                config.max_iter_convex,
                rf"$\delta={delta:g}$",
                f_star=problem.f_star,
                adaptive=True,
            )
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)

    for i, curve in enumerate(pair_curves):
        ax1.plot(
            np.arange(len(curve.residuals)),
            curve.residuals,
            label=curve.label,
            **_style(i),
        )
    threshold_1 = 2.0 * curve_auto.eps_max * problem.D
    ax1.axhline(
        threshold_1,
        color=_COLORS[3],
        linestyle=":",
        linewidth=1.5,
        label=rf"Оценка $2\varepsilon_{{N}} D \approx {threshold_1:.2e}$",
    )
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Итерация $k$")
    ax1.set_ylabel(r"$f(x_k) - f^*$")
    ax1.set_title(r"(а) Сравнение правил выбора шага")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    for i, curve in enumerate(delta_curves):
        ax2.plot(
            np.arange(len(curve.residuals)),
            curve.residuals,
            label=curve.label,
            **_style(i),
        )
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Итерация $k$")
    ax2.set_ylabel(r"$f(x_k) - f^*$")
    ax2.set_title(r"(б) Влияние параметра $\delta$ смешанной неточности")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)
    for c in pair_curves + delta_curves:
        log(
            f"  [Convex] {c.label}: final residual {c.residuals[-1]:.3e}, "
            f"M_max = {c.M_max:.4f}, 2*eps_max*D = {2.0 * c.eps_max * problem.D:.3e}",
            verbose=verbose,
        )
    return pair_curves, delta_curves


def experiment_nonconvex(
    problem: NonconvexProblem,
    config: ExperimentConfig,
    filename: str,
    interactive: bool,
    verbose: bool,
) -> list[Curve]:
    """Experiment 2: Non-convex QPT (arXiv:2605.25255) -- auto & fixed vs classical FW."""
    log("Experiment 2: non-convex QPT objective on the Euclidean ball", verbose=verbose)

    oracle_auto = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed + 2),
    )
    oracle_fixed = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed + 102),
    )
    oracle_class = MixedInexactOracle(
        obj=problem.obj,
        alpha=config.alpha,
        delta=config.delta,
        rng=np.random.default_rng(config.seed + 3),
    )

    curve_auto = run_proposed(
        problem.obj,
        problem.lmo,
        problem.x0,
        problem.L0,
        problem.L1,
        oracle_auto,
        config.max_iter_nonconvex,
        r"Автоподбор $(L_{0,k},L_{1,k})$",
        adaptive=True,
    )
    curve_fixed = run_proposed(
        problem.obj,
        problem.lmo,
        problem.x0,
        problem.L0,
        problem.L1,
        oracle_fixed,
        config.max_iter_nonconvex,
        r"Алгоритм~1, фикс. $(L_0,L_1)$",
        adaptive=False,
    )
    curve_class = run_classical(
        problem.obj,
        problem.lmo,
        problem.x0,
        oracle_class,
        config.max_iter_nonconvex,
        r"FW, шаг $\frac{2}{k+2}$",
    )
    curves = [curve_auto, curve_fixed, curve_class]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=_FIGSIZE, dpi=_DPI)

    iters_gap = np.arange(1, len(curve_auto.min_exact_gaps) + 1)
    for i, curve in enumerate(curves):
        ax1.loglog(
            iters_gap,
            curve.min_exact_gaps,
            label=curve.label,
            **_style(i),
        )
    ref_curve = curve_auto.min_exact_gaps[0] / np.sqrt(iters_gap)
    ax1.loglog(
        iters_gap,
        ref_curve,
        color=_COLORS[3],
        linestyle=":",
        linewidth=1.5,
        label=r"Наклон $k^{-1/2}$",
    )
    ax1.set_xlabel(r"Итерация $k$")
    ax1.set_ylabel(r"$\min_{0 \le j < k} G(x_j)$")
    ax1.set_title(r"(а) Минимальный зазор двойственности")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    for i, curve in enumerate(curves):
        ax2.plot(
            np.arange(len(curve.f_vals)),
            curve.f_vals,
            label=curve.label,
            **_style(i),
        )
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Итерация $k$")
    ax2.set_ylabel(r"$f(x_k)$")
    ax2.set_title(r"(б) Значение целевой функции")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    _save(filename, interactive, verbose)
    for c in curves:
        log(
            f"  [Nonconvex] {c.label}: min gap {c.min_exact_gaps[-1]:.3e}, "
            f"max f(x_k) = {max(c.f_vals):.6f}, final f(x_k) = {c.f_vals[-1]:.6f}, "
            f"M_max = {c.M_max:.4f}, 2*eps_max*D = {2.0 * c.eps_max * problem.D:.3e}",
            verbose=verbose,
        )
    return curves


def run_experiments(verbose: bool = False, interactive: bool = False):
    """Run all experiments and generate PGF figures."""
    log("=" * 80, verbose=verbose)
    log("Frank-Wolfe with mixed gradient inexactness, (L0, L1)-smooth optimization", verbose=verbose)
    log("=" * 80, verbose=verbose)

    if not interactive:
        preamble()
    else:
        try:
            matplotlib.use("TkAgg")
        except Exception:
            log("TkAgg backend not available", verbose=verbose)

    config = ExperimentConfig()

    convex_problem = setup_convex_problem(config)
    log(
        f"Convex l2-ball: L0={convex_problem.L0:.6f}, L1={convex_problem.L1:.6f}, "
        f"L={convex_problem.L:.6f}, f(x0)={float(convex_problem.obj(convex_problem.x0)):.6f}, "
        f"f*={convex_problem.f_star:.8f}, gap(x*)={convex_problem.f_star_gap:.3e}",
        verbose=verbose,
    )

    nonconvex_problem = setup_nonconvex_problem(config)
    log(
        f"Non-convex QPT ball: dim={nonconvex_problem.obj.dim}, "
        f"meas={nonconvex_problem.obj.num_measurements}, "
        f"L0={nonconvex_problem.L0:.4f}, L1={nonconvex_problem.L1:.4f}, "
        f"D={nonconvex_problem.D:.2f}, f(x0)={float(nonconvex_problem.obj(nonconvex_problem.x0)):.6f}",
        verbose=verbose,
    )

    experiment_convex(
        convex_problem, config, _figure_name(1), interactive, verbose
    )
    experiment_nonconvex(
        nonconvex_problem, config, _figure_name(2), interactive, verbose
    )

    log("Done.", verbose=verbose)
