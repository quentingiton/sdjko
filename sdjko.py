"""sdjko: Semi-Discrete JKO flows (towards the standard Gaussian)

``sdjko_figures.py`` draws the figures from the files that section 9 writes.

It is slow at the paper's parameters: a point needs a few GB
of memory and a lot of patience.
Section 9 runs a whole experiment one point
at a time and writes each point to disk to allow for resuming a stopped run:

    python sdjko.py e1
    python sdjko.py e1 --set n_steps=3
    python sdjko.py e3 --faithful

Dependencies: numpy and scipy. POT (``import ot``) for the distances at d >= 2.
pysdot 0.2.39 for E4's optimal-transport reference.

    1. Settings                     5. Certificate and barycentres
    2. Geometry                     6. One JKO step, and the flow
    3. Laguerre cells               7. Metrics
    4. Projected SGD                8. The experiments
                                    9. Running a whole experiment, and resuming
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtri

# =============================================================================
# 1. Settings
# =============================================================================

# ``Flow()`` runs the fast code. The paper does not describe it: it uses batched
# pSGD with draws from gamma, a warm start, and barycentres from gamma.
# ``Flow(**FAITHFUL)`` runs (almost) exactly the algorithm the paper studies.

BARY_Q_MAX_D = 10                                       # "auto" takes barycentres from gamma from this d up
CERT_FACTOR = 256                                       # certificate sample size: 256 exp(max theta) N
MC_PREFACTOR = 56.0 / 3.0                               # Corollary 5.13's  constant in the barycentre budget
REF_SEED = 20260724                                     # the fixed reference sample for distances at d >= 2
K_PER_N = 1_000_000 / 512                               # pSGD updates per step, per site
CERT_CAP_D1, CERT_CAP_D2_UP = 512_000_000, 10_000_000   # certificate sample caps


def k_budget(n: int, tau: float) -> tuple[int, int]:
    """K for a warm-started step, and step 1's multiple of it, at N sites."""
    scale = min(1.0, 10.0 * float(tau))
    return int(round(int(round(K_PER_N * n)) * scale)), int(round(1.0 / scale))


@dataclass(frozen=True)
class Flow:
    """One flow's settings. The defaults are the fast code.

    k_max: pSGD updates per step. None: from k_budget.
    n1_budget_factor: step 1 runs this many times k_max. None: from k_budget.
    m_bary: least number of barycentre samples.
    m_bary_cap: cap on M_req. None: no cap.
    m_cert_cap: most certificate samples. None: CERT_CAP_D1 at d = 1,
        CERT_CAP_D2_UP above.
    aniso_samples: samples for the cell shapes. 0: no cell shapes.
    warm_start: start step n >= 2 from the previous theta, not from theta_tilde.
    bary_proposal: where barycentre samples come from: "q", "gamma", or "auto"
        (q below BARY_Q_MAX_D, gamma from it up).
    psgd_proposal: where psgd draws from: "q" or "gamma".
    psgd_mode: "batched" runs psgd_batched, "single" runs psgd.
    psgd_batch: draws per batched update. 0 means N.
    psgd_alpha0: the first batched step.
    """

    tau: float
    n_steps: int
    seed: int
    k_max: int | None = None
    n1_budget_factor: int | None = None
    m_bary: int = 262_144
    m_bary_cap: int | None = 10_000_000
    m_cert_cap: int | None = None
    aniso_samples: int = 0
    warm_start: bool = True
    bary_proposal: str = "gamma"
    psgd_proposal: str = "gamma"
    psgd_mode: str = "batched"
    psgd_batch: int = 32
    psgd_alpha0: float = 0.1


# Algorithm T as the paper states it.
ALGORITHM_T = dict(psgd_mode="single", psgd_batch=0, psgd_proposal="q", bary_proposal="auto",
                   warm_start=False, m_bary_cap=None, k_max=4_000_000, n1_budget_factor=10,
                   m_cert_cap=CERT_CAP_D1)
# The faithful code: Algorithm T, with barycentres from q.
FAITHFUL = dict(ALGORITHM_T, bary_proposal="q", m_bary=0)
FAITHFUL_M_CAP = 100_000_000


def identity_seed(key: str) -> int:
    """Seed derived from a point's identity, so it does not depend on the grid.
    
    The key is hashed, so changing a single character of it changes the seed,
    and so the results.

    Some keys use the experiments' names from an earlier verison of the code,
    before they were renumbered: "e4_small_tau" in e2_point, "e5" in e3_point
    and "e7" in e4_point. They are kept as they are, so that the code still
    gives the published results.
    """
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:7], "big")


# =============================================================================
# 2. Geometry
# =============================================================================

def radii(x0: np.ndarray, tau: float):
    """R_star, R0 and Rmax = max(R0, R_star), from the initial cloud.

    The cloud is kept in the ball of radius Rmax.
    """
    n = x0.shape[0]
    r_star = float(np.sqrt(2.0 * (1.0 + tau) / tau * np.log(2.0 * n)))  # Theorem 4.2
    r0 = float(np.max(np.linalg.norm(x0, axis=1)))
    return r_star, r0, max(r0, r_star)


def theta_tilde(x: np.ndarray, tau: float) -> np.ndarray:
    """Centre of the paper's box for theta: ||x_i||^2 / (2(1+tau)) + const."""
    n, d = x.shape
    const = 0.5 * d * np.log((1.0 + tau) / tau) - 0.5 * np.log(n)
    return np.einsum("ij,ij->i", x, x) / (2.0 * (1.0 + tau)) + const


def log_abar(x: np.ndarray, tau: float) -> float:
    """ln Abar_N, which is <= 0.

    Abar_N = min{1, 1/(N F_d(t_N))}, with t_N = eps_N / (2 sqrt(tau(1+tau))),
    eps_N the cloud's minimal separation and F_d(t) = P(d/2, t^2/2).
    The paper's box is B_inf(theta_tilde + ln(Abar)/2, (ln N + ln Abar)/2).
    With ln Abar = 0, it is the plain ln(N)/2 box.
    """
    from scipy.special import gammainc
    from scipy.spatial import cKDTree
    n, d = x.shape
    eps = float(cKDTree(x).query(x, k=2)[0][:, 1].min())
    t = eps / (2.0 * np.sqrt(tau * (1.0 + tau)))
    nf = n * float(gammainc(0.5 * d, 0.5 * t * t))
    return -float(np.log(nf)) if nf > 1.0 else 0.0


def c_qg(n: int) -> float:
    """Quadratic-growth constant of G on the paper's box. It sets the pSGD step."""
    return (np.log(n) - 1.0 + 1.0 / n) / (n * np.log(n) ** 2)


def q_scale(tau: float, rmax: float) -> float:
    """The scale s of the paper's proposal q = N(0, s^2 I).

    s^2 = 2 tau/(1+tau) + (Rmax/(1+tau))^2.
    """
    return np.sqrt(2.0 * tau / (1.0 + tau) + (rmax / (1.0 + tau)) ** 2)


def project_ball(x: np.ndarray, radius: float) -> np.ndarray:
    """Pull each row of x back into the Euclidean ball of the given radius."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x * np.minimum(1.0, radius / np.maximum(norms, 1e-300))


def sample_size(log_m: float, cap: int | None = None) -> int:
    """ceil(exp(log_m)), capped.

    Sizes are computed in log space because they can overflow.
    """
    log_ceil = float(np.log(cap)) if cap is not None else float(np.log(1 << 50))
    if log_m >= log_ceil:
        return int(cap) if cap is not None else 1 << 50
    return int(np.ceil(np.exp(log_m)))


# =============================================================================
# 3. Laguerre cells
# =============================================================================

# Site i's score at a point y is theta_i - ||x_i - y||^2 / (2 tau).
# The cell of y is the site with the highest score.
# The weight of y is w(y) = exp(highest score).

def site_scores(x: np.ndarray, theta: np.ndarray, y: np.ndarray, tau: float):
    """Every site's score at every sample, split in two parts:

        theta_i - ||x_i - y||^2/(2 tau) = [theta_i + y.x_i/tau - ||x_i||^2/(2 tau)]
                                          - ||y||^2/(2 tau).

    Returns the bracket, a (samples x sites) matrix, and the last term, a vector.
    """
    inv = 1.0 / tau
    bracket = (y @ x.T) * inv + (theta - 0.5 * inv * np.einsum("ij,ij->i", x, x))
    return bracket, 0.5 * inv * np.einsum("ij,ij->i", y, y)


def assign(x, theta, y, tau, block=250_000):
    """Each sample's cell, and its score max_i (theta_i - cost_i).

    Works on ``block`` samples at a time. The result does not depend on ``block``.
    """
    idx, score = np.empty(len(y), dtype=np.intp), np.empty(len(y))
    for a in range(0, len(y), block):
        bracket, ysq = site_scores(x, theta, y[a:a + block], tau)
        idx[a:a + block] = np.argmax(bracket, axis=1)
        score[a:a + block] = bracket[np.arange(len(bracket)), idx[a:a + block]] - ysq
    return idx, score


def psgd_batched(x, tau, half, k_iter, batch, rng, theta0, centre, alpha0):
    """The fast code's solver: pSGD with ``batch`` draws from gamma per update."""
    n, d = x.shape
    lo, hi = centre - half, centre + half
    theta = np.clip(np.array(theta0, float), lo, hi)
    k0 = 2.0 / (c_qg(n) * alpha0)
    wsum, wtot = np.zeros(n), 0.0
    for k in range(k_iter):
        wsum += (k0 + k) * theta
        wtot += k0 + k
        idx, score = assign(x, theta, rng.standard_normal((batch, d)), tau)
        g = np.bincount(idx, weights=np.exp(score), minlength=n) / batch - 1.0 / n
        theta = np.clip(theta - 2.0 / (c_qg(n) * (k0 + k)) * g, lo, hi)
    return wsum / wtot


# =============================================================================
# 4. Projected SGD on the dual (one JKO step's theta)
# =============================================================================

# pSGD minimises G(theta). A draw y in cell i gives the stochastic gradient
#     g = w(y) e_i - (1/N) 1.
# The update is theta <- theta - a_k g, clipped to the box.

def psgd(x, tau, half, k_max, rng, theta0, centre, proposal_scale=None):
    """Algorithm T's pSGD, with one draw per update.

    The step is a_k = 2 / (c_qg (k+1)). The box is [centre - half, centre + half].
    Draws come from gamma or, with ``proposal_scale`` = s, from q = N(0, s^2 I).
    With q, the cell term of the gradient is weighted by gamma/q(y) (Equation (3.1)).

    Returns 2/(K(K+1)) sum_k k theta^(k), where theta^(k) is the iterate before
    the k-th update.
    """
    n, d = x.shape
    lo, hi = centre - half, centre + half
    theta = np.clip(np.array(theta0, float), lo, hi)
    ys = rng.standard_normal((k_max, d))
    log_iw = np.zeros(k_max)                   # log(gamma/q)(y), 0 under gamma
    if proposal_scale is not None:
        s = proposal_scale
        ys = s * ys
        log_iw = d * np.log(s) - 0.5 * (1.0 - 1.0 / s**2) * np.einsum("ij,ij->i", ys, ys)

    weighted = np.zeros(n)

    for k in range(1, k_max + 1):
        y = ys[k - 1]
        cost = np.einsum("ij,ij->i", x - y, x - y) * (0.5 / tau)
        i = int(np.argmax(theta - cost))

        a_k = 2.0 / (c_qg(n) * (k + 1))
        weighted += k * theta

        grad = np.full(n, -1.0 / n)
        grad[i] += np.exp(theta[i] - cost[i] + log_iw[k - 1])
        theta = np.clip(theta - a_k * grad, lo, hi)

    return weighted / (0.5 * k_max * (k_max + 1))


# =============================================================================
# 5. Certificate and barycentres
# =============================================================================

def certify(x, theta, tau, rng, cap):
    """Check the cell masses on a fresh sample of 256 exp(max theta) N points.

    Returns the masses p_i, their standard errors SE_i, and whether
    p_i - 2 SE_i >= 1/(2N) for every cell.
    """
    n, d = x.shape
    m = min(sample_size(np.log(CERT_FACTOR) + float(np.max(theta)) + np.log(n)),
            int(cap))
    y = rng.standard_normal((m, d))
    idx, score = assign(x, theta, y, tau)
    w = np.exp(score)
    p = np.bincount(idx, weights=w, minlength=n) / m
    second = np.bincount(idx, weights=w * w, minlength=n) / m
    se = np.sqrt(np.maximum(second - p**2, 0.0) / m)
    certified = bool(np.all(p - 2.0 * se >= 1.0 / (2 * n)))
    return dict(certified=certified, masses=p, stderr=se, m_used=m)


def barycentre_budget(max_theta, n, d, tau, rmax, m_bary, proposal="q",
                      cap=None) -> int:
    """The barycentre sample size that Corollary 5.13 asks for at this step:

        M = max(m_bary, min(cap, (56/3) V N ln(8 Rmax^2 N^{1/d}))).

    V bounds the importance weight:
        V = sqrt(e) (2 + Rmax^2 / (tau (1+tau)))^{d/2} for samples from q,
        V = 2 exp(max theta) for samples from gamma.

    ``cap`` = None means no cap. The cap never lowers M below m_bary.
    """
    if proposal == "q":
        log_v = 0.5 + 0.5 * d * np.log(2.0 + rmax * rmax / (tau * (1.0 + tau)))
    else:
        log_v = np.log(2.0) + float(max_theta)
    log_m = (np.log(MC_PREFACTOR) + log_v + np.log(n)
             + np.log(np.log(8.0 * rmax * rmax) + np.log(n) / d))
    m_req = sample_size(float(log_m))
    return max(int(m_bary), m_req if cap is None else min(m_req, int(cap)))


def cell_sums(idx, w, y, n):
    """Per cell: the mean of w 1{y in cell}, and of w y 1{y in cell}."""
    m, d = y.shape
    mass = np.bincount(idx, weights=w, minlength=n) / m
    first = np.stack([np.bincount(idx, weights=w * y[:, j], minlength=n)
                      for j in range(d)], axis=1) / m
    return mass, first


def mc_barycentres(x, theta, tau, m, rng, rmax, proposal="gamma"):
    """Move each site to the weighted mean of its cell's samples.

    The new sites are projected onto the ball of radius Rmax. A cell that no
    sample reached keeps its old site. Returns the new x, x before the
    projection, and the cell masses.

    "q": samples from q = N(0, s^2 I), s^2 = 2 tau/(1+tau) + (Rmax/(1+tau))^2,
    weighted by exp(score) gamma/q. This is the paper's estimator.
    "gamma": samples from gamma, weighted by exp(score).
    """
    n, d = x.shape
    s = q_scale(tau, rmax) if proposal == "q" else 1.0
    y = s * rng.standard_normal((m, d))
    idx, score = assign(x, theta, y, tau)
    if proposal == "q":   # log(gamma/q) = d ln s - ||y||^2 (1 - 1/s^2) / 2
        w = np.exp(score + d * np.log(s)
                   - 0.5 * (1.0 - 1.0 / s**2) * np.einsum("ij,ij->i", y, y))
    else:
        w = np.exp(score)
    mass, first = cell_sums(idx, w, y, n)
    hit = mass > 0
    x_bar = np.where(hit[:, None], first / np.where(hit, mass, 1.0)[:, None], x)
    return project_ball(x_bar, rmax), x_bar, mass


def cell_shape_ratios(x, theta, tau, m, rng, min_count=1) -> np.ndarray:
    """Each cell's shape ratio: the largest over the smallest singular value of
    the weighted covariance of its samples. 1 means round.

    NaN for a cell with fewer than ``min_count`` samples, or with a singular
    covariance. theta must have been solved for x.
    """
    n, d = x.shape
    y = rng.standard_normal((m, d))
    idx, score = assign(x, theta, y, tau)
    w = np.exp(score)
    counts = np.bincount(idx, minlength=n)
    mass, first = cell_sums(idx, w, y, n)
    second = np.zeros((n, d, d))
    for j in range(d):
        for k in range(j, d):
            v = np.bincount(idx, weights=w * y[:, j] * y[:, k], minlength=n) / m
            second[:, j, k] = second[:, k, j] = v
    keep = (mass > 0) & (counts >= min_count)
    mean = first[keep] / mass[keep, None]
    cov = second[keep] / mass[keep, None, None] - mean[:, :, None] * mean[:, None, :]
    sv = np.linalg.svd(cov, compute_uv=False)
    ratios = np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios[keep] = np.where(sv[:, -1] > 0, sv[:, 0] / sv[:, -1], np.nan)
    return ratios


# =============================================================================
# 6. One JKO step, and the flow
# =============================================================================

def jko_flow(x0: np.ndarray, flow: Flow):
    """Yield (n, x_n, theta_n, info) for n = 1 .. n_steps."""
    tau = flow.tau
    _, _, rmax = radii(x0, tau)
    step_seeds = np.random.SeedSequence(flow.seed).spawn(flow.n_steps)
    x, theta_prev = np.array(x0, float), None

    n_sites, d = x0.shape
    k_steady, k_first = k_budget(n_sites, tau)
    k_max = k_steady if flow.k_max is None else flow.k_max
    n1_factor = k_first if flow.n1_budget_factor is None else flow.n1_budget_factor
    cert_cap = flow.m_cert_cap if flow.m_cert_cap is not None \
        else (CERT_CAP_D1 if d == 1 else CERT_CAP_D2_UP)
    proposal = flow.bary_proposal if flow.bary_proposal != "auto" \
        else ("gamma" if d >= BARY_Q_MAX_D else "q")
    # pSGD's q uses the barycentres' s, fixed for the whole flow by rmax.
    sgd_scale = q_scale(tau, rmax) if flow.psgd_proposal == "q" else None

    for n, step_seed in enumerate(step_seeds, start=1):
        seed_sgd, seed_cert, seed_bary = step_seed.spawn(3)
        la = log_abar(x, tau)                   # ln Abar_N <= 0 lowers the box
        centre = theta_tilde(x, tau) + 0.5 * la
        half = 0.5 * (np.log(x.shape[0]) + la)
        theta0 = theta_prev if flow.warm_start and theta_prev is not None else centre

        k_step = k_max * (n1_factor if n == 1 else 1)
        rng_sgd = np.random.default_rng(seed_sgd)
        if flow.psgd_mode == "batched":
            theta = psgd_batched(x, tau, half, k_step, flow.psgd_batch or x.shape[0],
                                 rng_sgd, theta0, centre, flow.psgd_alpha0)
        else:
            theta = psgd(x, tau, half, k_step, rng_sgd, theta0, centre, sgd_scale)
        seed_cert.spawn(1)                      # skip the removed balancing stage's stream
        cert = certify(x, theta, tau, np.random.default_rng(seed_cert.spawn(1)[0]),
                       cert_cap)
        m_bary = barycentre_budget(np.max(theta), x.shape[0], x.shape[1], tau, rmax,
                                   flow.m_bary, proposal, flow.m_bary_cap)
        x_new, _, _ = mc_barycentres(x, theta, tau, m_bary,
                                     np.random.default_rng(seed_bary), rmax, proposal)
        shape = None
        if flow.aniso_samples and x.shape[1] >= 2:
            shape = cell_shape_ratios(x, theta, tau, flow.aniso_samples,
                                      np.random.default_rng(seed_bary.spawn(1)[0]))

        info = dict(k_used=k_step, certified=cert["certified"], m_bary=m_bary,
                    cell_shape=shape, box_log_abar=la)
        x, theta_prev = x_new, theta
        yield n, x, theta, info


# =============================================================================
# 7. Metrics
# =============================================================================

def w2_exact_1d(x: np.ndarray) -> float:
    """Exact W2 between N equally weighted points and N(0, 1), in closed form:

        W2^2 = mean(x^2) - 2 sum_i x_(i) (phi(z_{i-1}) - phi(z_i)) + 1,

    with z_i = Phi^{-1}(i/N) and phi(+-inf) = 0.
    """
    xs = np.sort(np.asarray(x, float).ravel())
    n = xs.size
    phi = np.zeros(n + 1)
    if n > 1:
        z = ndtri(np.arange(1, n) / n)
        phi[1:n] = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    sq = float(np.mean(xs * xs)) - 2.0 * float(np.dot(xs, phi[:-1] - phi[1:])) + 1.0
    return float(np.sqrt(max(sq, 0.0)))


def reference_sample(d: int, size: int) -> np.ndarray:
    """The fixed gamma sample that distances at d >= 2 are measured against."""
    return np.random.default_rng(REF_SEED).standard_normal((size, d))


def w2_emd(x: np.ndarray, ref: np.ndarray) -> float:
    """Exact discrete W2 between the cloud and the reference sample."""
    import ot
    cost = ot.dist(np.ascontiguousarray(x, float), np.ascontiguousarray(ref, float))
    a = np.full(len(x), 1.0 / len(x))
    b = np.full(len(ref), 1.0 / len(ref))
    return float(np.sqrt(max(ot.emd2(a, b, cost, numItermax=1_000_000), 0.0)))


def nearest_neighbour_distances(x: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree
    return cKDTree(x).query(x, k=2)[0][:, 1]


def plateau(values) -> float:
    """The plateau: the median of the last 10 values."""
    v = np.asarray(values, float)
    return float(np.median(v[-min(10, v.size):]))


# =============================================================================
# 8. The experiments
# =============================================================================

# Each ``eX_point`` computes one grid point and returns what that experiment
# measures. Production sizes are the defaults.
# ``settings`` are ``Flow`` fields: none for the fast code, ``**FAITHFUL`` for
# the faithful one.

SMALL_TAUS = (0.01, 0.03, 0.1)
SMALL_TAU_STEPS = {tau: int(round(3.0 / tau)) for tau in SMALL_TAUS}


def e1_cloud(n: int) -> np.ndarray:
    """E1's rho_0: the Gaussian mixture 0.5 N(-2, 0.2^2) + 0.5 N(2, 0.2^2),
    placed at its own quantiles.
    """
    half, rest = n // 2, n - n // 2
    lo = -2.0 + 0.2 * ndtri((np.arange(half) + 0.5) / half)
    hi = 2.0 + 0.2 * ndtri((np.arange(rest) + 0.5) / rest)
    return np.sort(np.concatenate([lo, hi]))[:, None]


def e1_point(tau, n, seed_index=0, *, n_steps=None, **settings):
    """E1 (d = 1): W2 to gamma after each step, the certificates and the clouds.
    """
    seed = identity_seed(f"e1_small_tau|tau={tau!r}|N={n}|s={seed_index}")
    flow = Flow(tau=tau, n_steps=n_steps or SMALL_TAU_STEPS[tau], seed=seed, **settings)
    x0 = e1_cloud(n)
    w2, certified, clouds = [w2_exact_1d(x0)], [], [x0[:, 0]]
    for _, x, _, info in jko_flow(x0, flow):
        w2.append(w2_exact_1d(x))
        certified.append(info["certified"])
        clouds.append(x[:, 0])
    return dict(w2=w2, plateau=plateau(w2), certified=certified, clouds=clouds)


# ---- E2: separation of the points, and cell shapes -------------------------

def shape_steps(tau, n_steps):
    """n = 1, the step nearest t = 1, and the last step."""
    return tuple(sorted({1, min(n_steps, max(1, int(round(1.0 / tau)))), n_steps}))


def e2_point(d, n, tau, seed_index, *, n_steps=None, aniso_samples=65_536, **settings):
    n_steps = n_steps or SMALL_TAU_STEPS[tau]
    # Old experiment name in the key: see idendity_seed. Do not rename it.
    seed = identity_seed(f"e4_small_tau|d={d}|N={n}|tau={tau!r}|s={seed_index}")
    flow = Flow(tau=tau, n_steps=n_steps, seed=seed, **settings)
    x0 = np.random.default_rng(seed).standard_normal((n, d))
    scale = n ** (1.0 / d)
    rows = [dict(n=0, scaled_min_dist=scale * nearest_neighbour_distances(x0).min())]
    x_prev = x0   # theta at step n was solved for the previous cloud
    for step, x, theta, _ in jko_flow(x0, flow):
        row = dict(n=step, scaled_min_dist=scale * nearest_neighbour_distances(x).min())
        if d == 2 and step in shape_steps(tau, n_steps):
            row["shape_ratios"] = cell_shape_ratios(
                x_prev, theta, tau, aniso_samples,
                np.random.default_rng([seed, 77, step]), min_count=d + 1)
            row["site_radius"] = np.linalg.norm(x_prev, axis=1)  # per cell, same order
        rows.append(row)
        x_prev = x
    return rows


# ---- E3: how the plateau scales with dimension -----------------------------

E3_TAU = 0.1
E3_REFERENCE_SIZE = {2: 100_000, 3: 100_000, 5: 86_963, 10: 61_834}  # reference sample size per d


def e3_point(d, n, seed_index, *, n_steps=30, emd_ref_size=None,
             aniso_samples=65_536, **settings):
    """E3: how the plateau scales with dimension, from an iid gamma cloud.

    Also records the cloud's separation and the median cell shape at every step.
    """
    # Old experiment name in the key: see idendity_seed. Do not rename it.
    seed = identity_seed(f"e5|d={d}|N={n}|tau={E3_TAU!r}|s={seed_index}")
    flow = Flow(tau=E3_TAU, n_steps=n_steps, seed=seed,
                **{"m_cert_cap": CERT_CAP_D2_UP, "aniso_samples": aniso_samples,
                   **settings})
    x0 = np.random.default_rng(seed).standard_normal((n, d))
    ref = None if d == 1 else reference_sample(d, emd_ref_size or E3_REFERENCE_SIZE[d])
    tail_from = max(0, n_steps + 1 - 10)
    threshold = nearest_neighbour_distances(x0).min()   # the start's own separation
    rows, x_prev = [], x0   # theta at step n was solved for the previous cloud
    for step, x, theta, info in jko_flow(x0, flow):
        nn = nearest_neighbour_distances(x)
        row = dict(n=step, sep_scaled=n ** (1.0 / d) * nn.min(),
                   packed_frac=float(np.mean(nn >= threshold)),
                   certified=info["certified"], w2=np.nan)
        if step >= tail_from:
            row["w2"] = w2_exact_1d(x) if d == 1 else w2_emd(x, ref)
        if info["cell_shape"] is not None:
            finite = info["cell_shape"][np.isfinite(info["cell_shape"])]
            row["shape_median"] = float(np.median(finite)) if finite.size else np.nan
            if step in shape_steps(E3_TAU, n_steps):
                row["shape_ratios"] = info["cell_shape"]
                row["site_radius"] = np.linalg.norm(x_prev, axis=1)
        rows.append(row)
        x_prev = x
    return dict(rows=rows, plateau=plateau([r["w2"] for r in rows]))


# ---- E1 supplement: d = 2 clouds that start far from gamma -----------------

def e1_supp_cloud(rho0, n, rng):
    """The supplement's starting cloud: two moons, or a ring of eight Gaussians."""
    if rho0 == "moons":
        half, rest = n // 2, n - n // 2
        a, b = np.pi * rng.random(half), np.pi * rng.random(rest)
        pts = np.concatenate([np.stack([np.cos(a), np.sin(a)], 1),
                              np.stack([1.0 - np.cos(b), 0.5 - np.sin(b)], 1)])
        pts += 0.1 * rng.standard_normal(pts.shape)
        return pts - pts.mean(axis=0, keepdims=True)
    angles = 2.0 * np.pi * np.arange(8) / 8
    centres = 2.2 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return centres[rng.integers(0, 8, size=n)] + 0.2 * rng.standard_normal((n, 2))


def e1_supp_point(rho0, tau, n=1024, seed_index=0, *, n_steps=None,
                  emd_ref_size=E3_REFERENCE_SIZE[2], **settings):
    """E1 supplement: the cloud after every step, and the plateau."""
    seed = identity_seed(f"e1_supp_d2|{rho0}|N={n}|s={seed_index}")
    flow = Flow(tau=tau, n_steps=n_steps or SMALL_TAU_STEPS[tau], seed=seed,
                **{"m_cert_cap": CERT_CAP_D2_UP, **settings})
    x0 = e1_supp_cloud(rho0, n, np.random.default_rng(seed))
    ref = reference_sample(2, emd_ref_size)
    clouds, w2 = [x0], []
    for step, x, _, _ in jko_flow(x0, flow):
        clouds.append(x)
        if step >= flow.n_steps - 10 + 1:
            w2.append(w2_emd(x, ref))
    return dict(clouds=clouds, plateau=float(np.median(w2)))


# ---- E4: one JKO step at large tau against optimal transport ----------------

# Multiplying every score by tau does not change which site wins. So the step's
# cells are
#     argmax_i [tau theta_i - ||x_i - y||^2 / 2],
# the cells of the optimal transport from gamma onto the cloud, with potential
# psi = tau theta.
#
# As tau grows, the step's measure tends to gamma. So tau theta tends to the OT
# potential, and the new cloud tends to one step of Lloyd's algorithm for
# quantising gamma (each site moves to its cell's mean).
#
# The reference is the exact semi-discrete OT, computed by pysdot 0.2.39, with
# gamma described pixel by pixel on a box.

E4_TAUS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)

# pSGD runs E4_K_FACTOR times the default K. The cells compare theta_i with
# costs of order 1/tau, so theta must be accurate to about 1/tau.
E4_K_FACTOR = 1000
E4_OT_BOX, E4_OT_PX = 7.0, 1024      # gamma on [-7, 7]^2, 1024 x 1024 pixels
E4_EVAL_SEED, E4_CHECK_SEED = 70_000_002, 70_000_003


def gamma_image(box: float, px: int) -> np.ndarray:
    """gamma on [-box, box]^2, as a density that is constant on each pixel.

    Each pixel holds its exact gamma-mass. All but ~1e-12 of gamma lies inside
    the box.
    """
    from scipy.special import ndtr
    edges = np.linspace(-box, box, px + 1)
    m1 = np.diff(ndtr(edges))
    return np.outer(m1, m1) / (edges[1] - edges[0]) ** 2


def ot_reference(x, box=E4_OT_BOX, px=E4_OT_PX):
    """Optimal transport from gamma to uniform(x), for the cost ||x - y||^2 / 2.

    Returns the potential psi, with mean 0, and the gamma-centroids of the OT
    cells. The centroids are the cloud after one Lloyd step.

    pysdot's cells are argmin_i ||x_i - y||^2 - w_i, which is
    argmax_i w_i/2 - ||x_i - y||^2/2. So psi = w / 2.
    """
    import pysdot
    from pysdot.domain_types import ScaledImage
    n = x.shape[0]
    img = gamma_image(box, px)
    total = float(img.sum() * (2 * box / px) ** 2)
    ot = pysdot.OptimalTransport(positions=np.array(x, dtype=float),
                                 domain=ScaledImage([-box, -box], [box, box], img),
                                 masses=np.full(n, total / n))
    ot.adjust_weights()
    psi = 0.5 * np.asarray(ot.get_weights(), dtype=float)
    return psi - psi.mean(), np.asarray(ot.get_centroids(), dtype=float)


def e4_point(tau, n=128, seed_index=0, *, m_eval=1_000_000, m_check=4_000_000,
             ot_px=E4_OT_PX, **settings):
    """E4: one step at this tau, compared with the OT reference on a fixed
    gamma sample.
    """
    # Old experiment name in the key: see idendity_seed. Do not rename it.
    seed = identity_seed(f"e7|moons|N={n}|s={seed_index}")
    flow = Flow(tau=tau, n_steps=1, seed=seed,
                **{"k_max": E4_K_FACTOR * k_budget(n, tau)[0], **settings})
    x0 = e1_supp_cloud("moons", n, np.random.default_rng(seed))
    ((_, x1, theta, info),) = list(jko_flow(x0, flow))
    # theta was solved for x0, so the step's cells are those of (x0, theta).

    psi, x_lloyd = ot_reference(x0, E4_OT_BOX, ot_px)
    y = np.random.default_rng(E4_EVAL_SEED).standard_normal((m_eval, 2))
    idx_step, score = assign(x0, theta, y, tau)
    idx_ot, _ = assign(x0, psi, y, 1.0)            # cost ||x - y||^2 / 2: OT cells

    # Check the reference on a sample it was not fitted to. Each OT cell should
    # hold gamma-mass 1/N, up to this sample's noise.
    y_check = np.random.default_rng(E4_CHECK_SEED).standard_normal((m_check, 2))
    check_mass = np.bincount(assign(x0, psi, y_check, 1.0)[0], minlength=n) / m_check
    se = np.sqrt((1.0 / n) * (1 - 1.0 / n) / m_check)

    return dict(
        mismatch_mass=float(np.mean(idx_step != idx_ot)),  # gamma-mass in different cells
        ot_mass_z=float(np.max(np.abs(check_mass - 1.0 / n)) / se),
        certified=info["certified"],
        x0=x0, x1=x1, x_lloyd=x_lloyd, theta=theta, psi=psi)


# =============================================================================
# 9. Running a whole experiment, and resuming
# =============================================================================

def e1_grid():
    cells = ([(tau, n, 0) for tau in SMALL_TAUS for n in (64, 128, 256, 512)]
             + [(tau, 128, s) for tau in SMALL_TAUS for s in (1, 2)])
    return [dict(tau=tau, n=n, seed_index=s) for tau, n, s in cells]


def e2_grid():
    return [dict(d=d, n=n, tau=tau, seed_index=s) for d in (2, 3, 5) for n in (128, 512)
            for tau in SMALL_TAUS for s in range(10)]


E3_MAX_LOG2N = {1: 11, 2: 11, 3: 11, 5: 11, 10: 9}


def e3_grid(ds=(1, 2, 3, 5, 10)):
    """The fast code's grid. The faithful code runs ds=(1, 2, 3)."""
    points = []
    for d in ds:
        sizes = [2 ** k for k in range(6, E3_MAX_LOG2N[d] + 1)]
        for n in sizes:
            seeds = 10 if n in sizes[-2:] else 20
            points += [dict(d=d, n=n, seed_index=s) for s in range(seeds)]
    return points


def e1_supp_grid():
    return [dict(rho0=rho0, tau=tau) for rho0 in ("moons", "ring") for tau in SMALL_TAUS]


def e4_grid():
    return [dict(tau=tau) for tau in E4_TAUS]


EXPERIMENTS = {
    "e1": (e1_point, e1_grid), "e1_supp": (e1_supp_point, e1_supp_grid),
    "e2": (e2_point, e2_grid), "e3": (e3_point, e3_grid), 
    "e4": (e4_point, e4_grid),
}


def to_plain(obj):
    """Turn numpy arrays and numbers into lists and plain numbers, for json."""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def point_file(folder: Path, grid_args: dict) -> Path:
    return folder / ("_".join(f"{k}={v}" for k, v in grid_args.items()) + ".json")


def run_experiment(name: str, out="results", *, resume=True, faithful=False,
                   **settings):
    """Compute every point of an experiment's grid.

    Each point is written to ``<out>/<name>/<grid args>.json`` as
    ``{"args": ..., "result": ...}``. Points already on disk are read back, so a
    stopped run can resume. Points saved with different settings are refused.

    ``settings`` go to every point (for example ``n_steps=3``) and are saved
    with it. ``faithful=True`` runs FAITHFUL into ``<name>_faithful``. There,
    M is capped at FAITHFUL_M_CAP, except at E1, and E3 runs only d <= 3.
    ``resume=False`` recomputes the points already on disk.

    Returns the saved points.
    """
    point, grid = EXPERIMENTS[name]
    if faithful:
        cap = {} if name == "e1" else {"m_bary_cap": FAITHFUL_M_CAP}
        settings = {**FAITHFUL, **cap, **settings}
        grid = (lambda: e3_grid((1, 2, 3))) if name == "e3" else grid
    folder = Path(out) / (f"{name}_faithful" if faithful else name)
    folder.mkdir(parents=True, exist_ok=True)
    todo = grid()
    done = []
    for i, grid_args in enumerate(todo, start=1):
        args = {**grid_args, **settings}
        path = point_file(folder, grid_args)
        tag = f"{name} [{i}/{len(todo)}] {path.name}"
        if resume and path.exists():
            saved = json.loads(path.read_text())
            if saved["args"] != args:
                raise ValueError(
                    f"{path} was computed with {saved['args']}, and this run asks "
                    f"for {args}.  Use another output folder, or resume=False "
                    f"(--no-resume) to recompute it.")
            print(f"{tag}: already on disk", flush=True)
            done.append(saved)
            continue
        start = time.time()
        saved = {"args": args, "result": to_plain(point(**args))}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved))
        os.replace(tmp, path)
        print(f"{tag}: computed in {time.time() - start:.0f} s", flush=True)
        done.append(saved)
    return done


def load_points(name: str, out="results") -> list[dict]:
    """Every point of an experiment found on disk, complete or not."""
    folder = Path(out) / name
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


if __name__ == "__main__":
    import argparse
    import ast

    parser = argparse.ArgumentParser(
        description="Run one experiment's whole grid, one file per point; "
                    "points already on disk are kept.")
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--out", default="results", help="output folder")
    parser.add_argument("--no-resume", action="store_true",
                        help="recompute the points already on disk")
    parser.add_argument("--faithful", action="store_true",
                        help="run the faithful code instead of the default (fast) one")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="a setting for every point, e.g. --set n_steps=3 "
                             "(repeatable); runs with settings are not production runs")
    cli = parser.parse_args()

    def value(text):
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text

    overrides = {k: value(v) for k, v in (s.split("=", 1) for s in cli.set)}
    run_experiment(cli.experiment, cli.out, resume=not cli.no_resume,
                   faithful=cli.faithful, **overrides)
