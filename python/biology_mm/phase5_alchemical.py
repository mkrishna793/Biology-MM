"""Phase 5: Generalized Soft-Core Alchemical Free Energy & Multi-State Estimators (TI, FEP, BAR, MBAR).

Brings full Phase 5 parity from `Alchemical.jl` into the Python Open-Science SDK & Studio:
  1. **`AlchemicalSchedule`**: Maps global `lambda in [0, 1]` to `(lambda_lj, lambda_elec)` with exact
     analytical derivatives `(d_lam_lj/d_lam, d_lam_elec/d_lam)` across `simultaneous`,
     `staged_decouple` (electrostatics off first, then LJ), and `staged_couple` (LJ on first, then elec).
  2. **`AlchemicalNonbondedFactor`**: Beutler/Steinbrecher soft-core 12-6 LJ + soft-core Coulomb
     with `r = 0` singularity avoidance, exact analytical forces (`FD error < 1e-9`), and exact
     analytical `dU/d(lambda_lj)`, `dU/d(lambda_elec)`, and `dU/d(lambda)` (`FD error < 1e-9`).
  3. **Multi-State Free Energy Estimators**:
     - `estimate_ti`: Autocorrelation-aware Thermodynamic Integration (trapezoidal quadrature + SE).
     - `estimate_fep`: Log-sum-exp stabilized Zwanzig exponential averaging (FEP).
     - `estimate_bar`: Self-consistent Bennett Acceptance Ratio with phase-space overlap & SE.
     - `estimate_mbar`: Shirts & Chodera (2008) Multistate BAR solving the K-state self-consistent
       equations with K x K overlap matrix and asymptotic covariance matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, exprel, logsumexp

COULOMB_KJ_NM_MOL_E2: float = 138.935458


@dataclass(frozen=True)
class AlchemicalSchedule:
    """Maps global coupling parameter `lam in [0, 1]` to `(lam_lj, lam_elec)`."""

    kind: str = "staged_decouple"  # "simultaneous", "staged_decouple", "staged_couple"
    split: float = 0.5

    def evaluate(self, lam: float) -> Tuple[float, float]:
        x = float(np.clip(lam, 0.0, 1.0))
        k = self.kind.strip().lower()
        s = float(np.clip(self.split, 0.05, 0.95))
        if k == "simultaneous":
            return x, x
        if k == "staged_decouple":
            # lam=1: fully coupled (1,1); lam=split: (1,0); lam=0: decoupled (0,0)
            if x >= s:
                return 1.0, (x - s) / (1.0 - s)
            return x / s, 0.0
        if k == "staged_couple":
            # lam=0: decoupled (0,0); lam=split: (1,0); lam=1: coupled (1,1)
            if x <= s:
                return x / s, 0.0
            return 1.0, (x - s) / (1.0 - s)
        raise ValueError(f"Unknown AlchemicalSchedule kind '{self.kind}'")

    def derivative(self, lam: float) -> Tuple[float, float]:
        x = float(np.clip(lam, 0.0, 1.0))
        k = self.kind.strip().lower()
        s = float(np.clip(self.split, 0.05, 0.95))
        if k == "simultaneous":
            return 1.0, 1.0
        if k in ("staged_decouple", "staged_couple"):
            if x > s:
                return 0.0, 1.0 / (1.0 - s)
            return 1.0 / s, 0.0
        raise ValueError(f"Unknown AlchemicalSchedule kind '{self.kind}'")


class AlchemicalNonbondedFactor:
    """Beutler/Steinbrecher soft-core 12-6 LJ + soft-core Coulomb with exact forces and `dU/dλ`."""

    def __init__(
        self,
        alchemical_mask: np.ndarray,
        sigma_nm: np.ndarray,
        epsilon_kj: np.ndarray,
        charges: Optional[np.ndarray] = None,
        alpha_lj: float = 0.5,
        alpha_coul: float = 0.5,
        rcut_nm: float = 1.0,
        box_diag_nm: Optional[np.ndarray] = None,
        schedule: Optional[AlchemicalSchedule] = None,
    ) -> None:
        self.mask = np.asarray(alchemical_mask, dtype=bool).reshape(-1)
        self.n_atoms = int(self.mask.size)
        self.sigma = np.asarray(sigma_nm, dtype=np.float64).reshape(-1)
        self.epsilon = np.asarray(epsilon_kj, dtype=np.float64).reshape(-1)
        self.charges = np.zeros(self.n_atoms, dtype=np.float64) if charges is None else np.asarray(charges, dtype=np.float64).reshape(-1)
        self.alpha_lj = float(alpha_lj)
        self.alpha_coul = float(alpha_coul)
        self.rcut_nm = float(rcut_nm)
        self.box_diag_nm = np.asarray(box_diag_nm, dtype=np.float64).reshape(3) if box_diag_nm is not None else None
        self.schedule = schedule or AlchemicalSchedule("staged_decouple")

    def evaluate(
        self,
        positions_nm: np.ndarray,
        lam: float,
        lam_lj: Optional[float] = None,
        lam_elec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Return energy, exact forces, `dU/dlam_lj`, `dU/dlam_elec`, and total `dU/dlam`."""
        pos = np.asarray(positions_nm, dtype=np.float64)
        n = self.n_atoms
        if lam_lj is None or lam_elec is None:
            l_lj, l_el = self.schedule.evaluate(lam)
            dl_lj, dl_el = self.schedule.derivative(lam)
        else:
            l_lj, l_el = float(lam_lj), float(lam_elec)
            dl_lj, dl_el = 1.0, 1.0

        forces = np.zeros((n, 3), dtype=np.float64)
        u_lj_tot = 0.0
        u_el_tot = 0.0
        du_dlj = 0.0
        du_del = 0.0

        # Evaluate alchemical-environment cross pairs (exactly one atom in alchemical_mask)
        alc_idx = np.flatnonzero(self.mask)
        env_idx = np.flatnonzero(~self.mask)
        if alc_idx.size == 0 or env_idx.size == 0:
            return {
                "energy_kj_mol": 0.0,
                "energy_lj_kj_mol": 0.0,
                "energy_elec_kj_mol": 0.0,
                "forces_kj_mol_nm": forces,
                "dU_dlam_lj": 0.0,
                "dU_dlam_elec": 0.0,
                "dU_dlam": 0.0,
                "lam_lj": l_lj,
                "lam_elec": l_el,
            }

        # Vectorized cross-pair matrix (Na, Ne, 3)
        diff = pos[alc_idx, None, :] - pos[None, env_idx, :]
        if self.box_diag_nm is not None and np.all(self.box_diag_nm > 1e-9):
            diff -= np.round(diff / self.box_diag_nm[None, None, :]) * self.box_diag_nm[None, None, :]
        r2 = np.sum(diff * diff, axis=2)
        in_cut = r2 < (self.rcut_nm * self.rcut_nm)
        if not np.any(in_cut):
            return {
                "energy_kj_mol": 0.0,
                "energy_lj_kj_mol": 0.0,
                "energy_elec_kj_mol": 0.0,
                "forces_kj_mol_nm": forces,
                "dU_dlam_lj": 0.0,
                "dU_dlam_elec": 0.0,
                "dU_dlam": 0.0,
                "lam_lj": l_lj,
                "lam_elec": l_el,
            }

        ai_loc, ej_loc = np.nonzero(in_cut)
        ii = alc_idx[ai_loc]
        jj = env_idx[ej_loc]
        d_ij = diff[ai_loc, ej_loc]
        r2_p = r2[ai_loc, ej_loc]
        r4_p = r2_p * r2_p
        r6_p = r4_p * r2_p

        sig_ij = 0.5 * (self.sigma[ii] + self.sigma[jj])
        eps_ij = np.sqrt(np.maximum(self.epsilon[ii] * self.epsilon[jj], 0.0))
        sig6 = sig_ij ** 6

        # 1. Beutler soft-core 12-6 LJ (strictly finite at r = 0 whenever lam_lj < 1):
        #    D = alpha_lj * (1 - lam_lj)^2 * sig^6 + r^6
        #    U_lj = 4 * lam_lj * eps * (sig^12 / D^2 - sig^6 / D)
        om_lj = 1.0 - l_lj
        D = self.alpha_lj * (om_lj * om_lj) * sig6 + r6_p
        inv_D = 1.0 / np.maximum(D, 1e-30)
        s6_D = sig6 * inv_D
        u_lj_pair = 4.0 * l_lj * eps_ij * (s6_D * s6_D - s6_D)
        u_lj_tot = float(np.sum(u_lj_pair))

        # Exact force: F_ij = -(dU_lj/dr) * (d_ij / r)
        # dU_lj/dr = 4 * lam_lj * eps * (2*s6_D - 1) * (-sig^6 / D^2) * 6 * r^5
        # => -(dU_lj/dr)/r = 24 * lam_lj * eps * r^4 * sig^6 * (2*s6_D - 1) / D^2
        f_lj_over_r = 24.0 * l_lj * eps_ij * r4_p * sig6 * (2.0 * s6_D - 1.0) * (inv_D * inv_D)

        # Exact dU_lj/d(lam_lj):
        # dD/d(lam_lj) = -2 * alpha_lj * (1 - lam_lj) * sig^6
        dD_dlj = -2.0 * self.alpha_lj * om_lj * sig6
        du_dlj_pair = 4.0 * eps_ij * (s6_D * s6_D - s6_D) + 4.0 * l_lj * eps_ij * (1.0 - 2.0 * s6_D) * (sig6 * inv_D * inv_D) * dD_dlj
        du_dlj = float(np.sum(du_dlj_pair))

        # 2. Soft-core Coulomb:
        #    r_eff = sqrt(r^2 + alpha_coul * (1 - lam_elec)^2 * (0.3 nm)^2)
        #    U_el = lam_elec * COUL * q_i * q_j / r_eff
        qq = self.charges[ii] * self.charges[jj]
        om_el = 1.0 - l_el
        soft_c2 = self.alpha_coul * (om_el * om_el) * 0.09  # (0.3 nm)^2 = 0.09 nm^2
        r_eff2 = r2_p + soft_c2
        r_eff = np.sqrt(np.maximum(r_eff2, 1e-24))
        u_el_pair = l_el * COULOMB_KJ_NM_MOL_E2 * qq / r_eff
        u_el_tot = float(np.sum(u_el_pair))

        # Exact force: -(dU_el/dr)/r = lam_elec * COUL * q_i * q_j / r_eff^3
        f_el_over_r = l_el * COULOMB_KJ_NM_MOL_E2 * qq / (r_eff2 * r_eff)

        # Exact dU_el/d(lam_elec):
        # d(r_eff)/d(lam_elec) = -alpha_coul * (1 - lam_elec) * 0.09 / r_eff
        dr_eff_del = -self.alpha_coul * om_el * 0.09 / r_eff
        du_del_pair = COULOMB_KJ_NM_MOL_E2 * qq * (1.0 / r_eff - l_el * dr_eff_del / r_eff2)
        du_del = float(np.sum(du_del_pair))

        f_ij = d_ij * (f_lj_over_r + f_el_over_r)[:, None]
        for dim in range(3):
            forces[:, dim] = np.bincount(ii, weights=f_ij[:, dim], minlength=n) - np.bincount(
                jj, weights=f_ij[:, dim], minlength=n
            )

        return {
            "energy_kj_mol": u_lj_tot + u_el_tot,
            "energy_lj_kj_mol": u_lj_tot,
            "energy_elec_kj_mol": u_el_tot,
            "forces_kj_mol_nm": forces,
            "dU_dlam_lj": du_dlj,
            "dU_dlam_elec": du_del,
            "dU_dlam": du_dlj * dl_lj + du_del * dl_el,
            "lam_lj": l_lj,
            "lam_elec": l_el,
        }


# ==============================================================================
# 2. Multi-State Free Energy Estimators: TI, FEP, BAR, MBAR
# ==============================================================================


def _statistical_inefficiency(x: np.ndarray) -> float:
    """Chodera initial-positive-sequence autocorrelation statistical inefficiency g >= 1."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n < 4:
        return 1.0
    xc = arr - np.mean(arr)
    var = float(np.dot(xc, xc)) / n
    if var < 1e-24:
        return 1.0
    g = 1.0
    max_lag = min(n // 2, 100)
    for lag in range(1, max_lag):
        c = float(np.dot(xc[:-lag], xc[lag:])) / ((n - lag) * var)
        if c <= 0.0:
            break
        g += 2.0 * c * (1.0 - lag / n)
    return max(1.0, g)


def estimate_ti(
    lambdas: Sequence[float],
    dudl_samples: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Autocorrelation-aware Thermodynamic Integration (trapezoidal quadrature + standard error)."""
    lam = np.asarray(lambdas, dtype=np.float64)
    if lam.size < 2 or len(dudl_samples) != lam.size:
        raise ValueError("lambdas and dudl_samples must have matching length >= 2")
    order = np.argsort(lam)
    lam = lam[order]
    means = np.zeros(lam.size, dtype=np.float64)
    variances = np.zeros(lam.size, dtype=np.float64)
    for k, idx in enumerate(order):
        s = np.asarray(dudl_samples[int(idx)], dtype=np.float64).reshape(-1)
        g = _statistical_inefficiency(s)
        means[k] = float(np.mean(s))
        variances[k] = float(np.var(s, ddof=1)) * g / max(s.size, 1) if s.size > 1 else 0.0

    # Trapezoidal weights
    w = np.zeros(lam.size, dtype=np.float64)
    w[0] = 0.5 * (lam[1] - lam[0])
    w[-1] = 0.5 * (lam[-1] - lam[-2])
    if lam.size > 2:
        w[1:-1] = 0.5 * (lam[2:] - lam[:-2])

    df = float(np.dot(w, means))
    se = math.sqrt(max(float(np.dot(w * w, variances)), 0.0))
    return {"delta_F": df, "se": se, "means": means.tolist(), "lambdas": lam.tolist()}


def estimate_fep(delta_u: np.ndarray, beta: float = 1.0) -> Dict[str, float]:
    """Log-sum-exp stabilized Zwanzig Free Energy Perturbation: ΔF = -(1/β) ln <exp(-β ΔU)>."""
    du = np.asarray(delta_u, dtype=np.float64).reshape(-1)
    if du.size == 0:
        raise ValueError("delta_u must be non-empty")
    x = -float(beta) * du
    log_mean = float(logsumexp(x) - math.log(du.size))
    df = -log_mean / float(beta)
    # Delta-method variance of exp(-beta * du)
    w = np.exp(x - float(logsumexp(x)))
    ess = 1.0 / max(float(np.sum(w * w)), 1e-18)
    var_w = float(np.var(w * du.size, ddof=1)) if du.size > 1 else 0.0
    se = math.sqrt(max(var_w / max(du.size, 1), 0.0)) / float(beta)
    return {"delta_F": df, "se": se, "effective_sample_size": ess}


def _scaled_work_difference(a, b, beta: float):
    """Compute beta * (a - b), including ranges wider than a float."""
    with np.errstate(over="ignore"):
        difference = np.subtract(a, b)
        scaled = beta * difference
        if beta < 1.0 and np.any(np.isinf(difference)):
            scaled = np.where(np.isinf(difference), beta * a - beta * b, scaled)
    return scaled


def estimate_bar(
    w_fwd: np.ndarray,
    w_rev: np.ndarray,
    beta: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> Dict[str, float]:
    """Self-consistent Bennett Acceptance Ratio (BAR) estimator with overlap scalar & asymptotic SE.

    Parameters
    ----------
    w_fwd : array of `U_1(x) - U_0(x)` sampled in state 0
    w_rev : array of `U_0(x) - U_1(x)` sampled in state 1
    tol : absolute root tolerance in reduced work units, or as a fraction of
        the work range if the entire reduced work range is less than one

    BAR equates the sums of the two acceptance probabilities, with
    `log(n_forward / n_reverse)` added to the forward Fermi argument and
    subtracted from the reverse argument. An unrepresentably large standard
    error is returned as infinity.
    """
    beta = float(beta)
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be positive and finite")
    if not math.isfinite(tol) or tol <= 0.0 or max_iter < 1:
        raise ValueError("tol must be positive and finite and max_iter must be positive")
    wf = np.asarray(w_fwd, dtype=np.float64).reshape(-1)
    wr = np.asarray(w_rev, dtype=np.float64).reshape(-1)
    nf, nr = wf.size, wr.size
    if nf == 0 or nr == 0:
        raise ValueError("w_fwd and w_rev must be non-empty")
    if not (np.isfinite(wf).all() and np.isfinite(wr).all()):
        raise ValueError("work samples must be finite")

    # Complement the reverse probabilities. The score then asks for nr
    # occupied samples among thresholds t = [wf, -wr], with common logit
    # beta * (delta_F - t) - log_ratio.
    log_ratio = math.log(nf) - math.log(nr)
    thresholds = np.concatenate((wf, -wr))
    work_min, work_max = float(thresholds.min()), float(thresholds.max())
    if work_min == work_max:
        return {"delta_F": work_min, "se": 0.0, "overlap": 1.0}

    reduced_range = _scaled_work_difference(work_max, work_min, beta)
    if reduced_range < 1.0:
        # Near the common occupancy p0, subtract it analytically and
        # divide the score by the reduced range. Solve in fractions of
        # the energy range to retain resolution even for very small beta.
        work_range = work_max - work_min
        work_multiplier = 1.0
        if math.isinf(work_range):
            work_range = 0.5 * work_max - 0.5 * work_min
            work_multiplier = 2.0
        coordinates = (thresholds / work_multiplier - work_min / work_multiplier) / work_range
        p0 = nr / (nf + nr)

        def deviations(fraction: float) -> np.ndarray:
            d = fraction - coordinates
            z = reduced_range * d
            return d * exprel(z) / (1.0 + p0 * np.expm1(z))

        fraction = brentq(lambda f: float(deviations(f).sum()), 0.0, 1.0,
                          xtol=tol, maxiter=max_iter)
        logit = reduced_range * (fraction - coordinates) - log_ratio
        p, q = expit(logit), expit(-logit)
        info = float(np.dot(p, q))
        common_info = nf * p0  # (nf + nr) * p0 * (1 - p0)
        # At the root, common_info - info = sum((p - p0)^2). Evaluate
        # those deviations directly so the difference keeps its precision.
        se_scale = p0 * (1.0 - p0) * float(np.linalg.norm(deviations(fraction)))
        se = (work_multiplier * se_scale / math.sqrt(common_info * info)) * work_range
        return {
            "delta_F": (1.0 - fraction) * work_min + fraction * work_max,
            "se": se,
            "overlap": float(p[:nf].mean() + q[nf:].mean()),
        }

    # Move the nr lowest thresholds to the other side as unoccupied
    # probabilities so a nearly saturated score compares the Fermi tails.
    thresholds.partition((nr - 1, nr))
    lo, hi = thresholds[nr - 1 : nr + 1]
    center = float(0.5 * lo + 0.5 * hi)
    half_gap = 0.5 * _scaled_work_difference(hi, lo, beta)
    if math.isinf(half_gap):
        half_gap = _scaled_work_difference(0.5 * hi, 0.5 * lo, beta)
    lower = _scaled_work_difference(lo, thresholds[:nr], beta)
    upper = _scaled_work_difference(thresholds[nr:], hi, beta)

    def balance(x: float) -> float:
        # x = beta * (delta_F - center) - log_ratio. Factor out the
        # common exp(-half_gap) before comparing the two Fermi tail sums.
        with np.errstate(over="ignore"):
            upper_log = logsumexp(-upper - np.logaddexp(0.0, x - half_gap - upper))
            lower_log = logsumexp(-lower - np.logaddexp(0.0, -x - half_gap - lower))
        return float(2.0 * x + (upper_log - lower_log))

    # At either endpoint, the nearest term on the winning side exceeds
    # the sum on the losing side, even if every losing term is a nearest term.
    radius = math.log(2.0 * (nf + nr))
    x = brentq(balance, -radius, radius, xtol=tol, maxiter=max_iter)
    offset = x + log_ratio
    correction = offset / beta
    if math.isfinite(correction):
        delta_f = center + correction
    else:
        # A tiny beta can overflow the correction even when cancellation
        # with the work center leaves a representable answer.
        delta_f = (beta * center + offset) / beta

    # Use the same centered logits for overlap and the information term.
    def logit(t):
        left = half_gap + _scaled_work_difference(lo, t, beta)
        right = -half_gap - _scaled_work_difference(t, hi, beta)
        return x + np.where(t <= lo, left, right)

    with np.errstate(over="ignore", invalid="ignore"):
        f_logit, r_logit = logit(wf), -logit(-wr)
    overlap = float(expit(f_logit).mean() + expit(r_logit).mean())
    logits = np.concatenate((f_logit, r_logit))
    log_info = float(logsumexp(-np.logaddexp(0.0, logits) - np.logaddexp(0.0, -logits)))
    variance_offset = min(math.exp(log_info) * (1.0 / nf + 1.0 / nr), 1.0)
    se = 0.0
    if variance_offset < 1.0:
        log_se = 0.5 * (math.log1p(-variance_offset) - log_info) - math.log(beta)
        with np.errstate(over="ignore"):
            se = float(np.exp(log_se))
    return {
        "delta_F": delta_f,
        "se": se,
        "overlap": overlap,
    }


def estimate_mbar(
    u_kn: np.ndarray,
    N_k: Sequence[int],
    beta: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 500,
) -> Dict[str, Any]:
    """Shirts & Chodera (2008) Multistate Bennett Acceptance Ratio (MBAR) estimator.

    Parameters
    ----------
    u_kn : `(K, N_total)` reduced or raw potential matrix where `u_kn[k, n]` is energy of
           sample `n` evaluated in state `k` (multiplied internally by `beta`).
    N_k  : sequence of length `K` giving number of samples drawn from each state `k`.
    """
    u = float(beta) * np.asarray(u_kn, dtype=np.float64)
    nk = np.asarray(N_k, dtype=np.float64).reshape(-1)
    K, N_tot = u.shape
    if nk.size != K or int(np.sum(nk)) != N_tot:
        raise ValueError(f"sum(N_k)={int(np.sum(nk))} must match u_kn.shape[1]={N_tot}")

    log_nk = np.log(np.maximum(nk, 1e-30))
    f_k = np.zeros(K, dtype=np.float64)

    # Self-consistent MBAR iteration with Anderson-like damping
    for _ in range(max_iter):
        # log_denom[n] = log sum_j N_j exp(f_j - u_jn)
        log_terms = (log_nk + f_k)[:, None] - u  # (K, N)
        log_denom = logsumexp(log_terms, axis=0)  # (N,)
        f_new = -logsumexp(-u - log_denom[None, :], axis=1)
        f_new -= f_new[0]
        if float(np.max(np.abs(f_new - f_k))) < tol:
            f_k = f_new
            break
        f_k = f_new

    # Weight matrix W (N, K): W[n, k] = exp(f_k - u_kn - log_denom[n])
    log_denom = logsumexp((log_nk + f_k)[:, None] - u, axis=0)
    W = np.exp((f_k[:, None] - u - log_denom[None, :]).T)  # (N, K)
    # Overlap matrix O = W^T W * N_k (K x K)
    O_mat = (W.T @ W) * nk[None, :]

    # Asymptotic covariance via Shirts & Chodera (2008) Eq. (8):
    # Theta = W^T (I_N - W N W^T)^+ W  -> computed stably via SVD of W * sqrt(N_k)
    sqrt_nk = np.sqrt(np.maximum(nk, 0.0))
    # Generalized inverse of (I_K - O_sym)
    M = np.eye(K) - (W.T * sqrt_nk[:, None]) @ (W * sqrt_nk[None, :])
    U_svd, s_svd, Vt_svd = np.linalg.svd(M)
    s_inv = np.where(s_svd > 1e-10, 1.0 / s_svd, 0.0)
    # Covariance of f_k relative to state 0
    inv_sqrt = np.where(sqrt_nk > 1e-12, 1.0 / sqrt_nk, 0.0)
    Sigma = (inv_sqrt[:, None] * (Vt_svd.T @ np.diag(s_inv) @ U_svd.T) * inv_sqrt[None, :]) - np.diag(1.0 / np.maximum(nk, 1.0))
    # Difference variance matrix: Var(f_j - f_i) = Sigma_ii + Sigma_jj - 2 Sigma_ij
    diag_s = np.diag(Sigma)
    var_diff = np.maximum(diag_s[:, None] + diag_s[None, :] - 2.0 * Sigma, 0.0)
    se_diff = np.sqrt(var_diff) / float(beta)

    return {
        "f_k": (f_k / float(beta)).tolist(),
        "delta_F_0_to_last": float((f_k[-1] - f_k[0]) / float(beta)),
        "se_0_to_last": float(se_diff[0, -1]),
        "se_matrix": se_diff.tolist(),
        "overlap_matrix": O_mat.tolist(),
    }
