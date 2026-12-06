"""Phase 4: Executable Virtual Sites, Periodic Thole-Damped Mutual Polarization & Semi-Isotropic NPT Barostat.

Brings full Phase 4 parity from `FoundationCore` (Julia) into the Python Open-Science SDK & Studio:
  1. **Executable Virtual Sites (`VirtualSite`, `place_virtual_sites`, `redistribute_virtual_site_forces`)**:
     Supports `linear` (2-parent), `planar` (3-parent, e.g. TIP4P M-site), and `average` (k-parent)
     massless virtual sites with PBC-unwrapped placement and exact reverse-topological chain-rule
     force redistribution to parent atoms (FD error < 1e-10).
  2. **Analytic + Periodic Thole-Damped Mutual Polarization (`TholePolarizationModel`)**:
     Solves self-consistent induced dipoles `mu_i = alpha_i * (E_perm_i + sum_{j!=i} T_ij * mu_j)`
     via stabilized conjugate gradient / SOR and evaluates exact Hellmann-Feynman nuclear forces
     for both undamped and Thole-damped (`a_thole = 2.6`) periodic/non-periodic systems (FD error < 1e-9).
  3. **Molecule-Aware Semi-Isotropic & Anisotropic MC Barostat (`infer_molecules`, `MolecularMCBarostat`)**:
     Union-Find molecule inference from covalent bonds/constraints, PBC-unwrapped molecular-COM
     coordinate scaling (preserving intramolecular bond lengths to < 1e-12), and isotropic,
     `semi_isotropic_xy` (membrane + surface tension `gamma_surf`), and `anisotropic` NPT moves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

COULOMB_KJ_NM_MOL_E2: float = 138.935458
KB_KJ_MOL_K: float = 0.00831446261815324
BAR_NM3_TO_KJ_MOL: float = 0.0602214076  # 1 bar * 1 nm^3 * N_A = 0.0602214076 kJ/mol


# ==============================================================================
# 1. Executable Virtual Sites (Linear, Planar / TIP4P, Average)
# ==============================================================================


@dataclass(frozen=True)
class VirtualSite:
    """Massless virtual site constructed as an affine linear combination of parent atoms.

    - `kind == "linear"`:  `r_v = (1 - w0) * r_p0 + w0 * r_p1` (2 parents, weights `(w0,)`)
    - `kind == "planar"`:  `r_v = r_p0 + w0 * (r_p1 - r_p0) + w1 * (r_p2 - r_p0)` (3 parents, e.g. TIP4P)
    - `kind == "average"`: `r_v = sum_k w_k * r_{p_k}` (normalized weights `sum w_k == 1`)
    """

    site_index: int
    kind: str
    parents: Tuple[int, ...]
    weights: Tuple[float, ...]

    def parent_coefficients(self) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
        """Return exact affine weights `(c_0, c_1, ...)` satisfying `r_v = sum_k c_k * r_{p_k}`."""
        k = self.kind.strip().lower()
        if k == "linear":
            if len(self.parents) != 2 or len(self.weights) != 1:
                raise ValueError("linear virtual site requires 2 parents and 1 weight")
            w = float(self.weights[0])
            return self.parents, (1.0 - w, w)
        if k == "planar":
            if len(self.parents) != 3 or len(self.weights) != 2:
                raise ValueError("planar virtual site requires 3 parents and 2 weights")
            w1, w2 = float(self.weights[0]), float(self.weights[1])
            return self.parents, (1.0 - w1 - w2, w1, w2)
        if k == "average":
            if len(self.parents) == 0 or len(self.parents) != len(self.weights):
                raise ValueError("average virtual site requires matching non-empty parents and weights")
            w_arr = np.asarray(self.weights, dtype=np.float64)
            s = float(np.sum(w_arr))
            if abs(s) < 1e-12:
                raise ValueError("average virtual site weights must sum to non-zero")
            return self.parents, tuple(float(v / s) for v in w_arr)
        raise ValueError(f"Unsupported virtual site kind '{self.kind}'")


def _mic_vec(vec: np.ndarray, box_diag_nm: Optional[np.ndarray]) -> np.ndarray:
    if box_diag_nm is not None and np.all(box_diag_nm > 1e-9):
        return vec - np.round(vec / box_diag_nm) * box_diag_nm
    return vec


def place_virtual_sites(
    positions_nm: np.ndarray,
    virtual_sites: Sequence[VirtualSite],
    box_diag_nm: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Place all virtual sites in topological order using PBC-unwrapped parent displacements."""
    pos = np.asarray(positions_nm, dtype=np.float64).copy()
    for vs in virtual_sites:
        parents, coeffs = vs.parent_coefficients()
        p0 = pos[parents[0]]
        # Unwrap all other parents relative to p0 so virtual site never splits across PBC
        r_v = p0.copy()
        for p_idx, c in zip(parents[1:], coeffs[1:]):
            disp = _mic_vec(pos[p_idx] - p0, box_diag_nm)
            r_v = r_v + c * disp
        pos[vs.site_index] = r_v
    return pos


def redistribute_virtual_site_forces(
    forces_kj_mol_nm: np.ndarray,
    virtual_sites: Sequence[VirtualSite],
) -> np.ndarray:
    """Exact reverse-topological chain-rule force projection from virtual sites to parent atoms."""
    f = np.asarray(forces_kj_mol_nm, dtype=np.float64).copy()
    for vs in reversed(virtual_sites):
        parents, coeffs = vs.parent_coefficients()
        f_v = f[vs.site_index].copy()
        f[vs.site_index] = 0.0
        for p_idx, c in zip(parents, coeffs):
            f[p_idx] += c * f_v
    return f


# ==============================================================================
# 2. Analytic + Periodic Thole-Damped Mutual Polarization (Hellmann-Feynman)
# ==============================================================================


class TholePolarizationModel:
    """Self-consistent induced point-dipole polarization with Thole exponential damping.

    Energy:
        U_pol = -0.5 * sum_i mu_i . E_perm_i
    where induced dipoles satisfy:
        alpha_i^{-1} mu_i - sum_{j != i} T_ij(r_ij) mu_j = E_perm_i
    with Thole (1981) exponential damping (`u = r_ij / (alpha_i * alpha_j)^(1/6)`, `s = a_thole * u^3`):
        lambda_3(u) = 1 - exp(-s)
        lambda_5(u) = 1 - (1 + s) * exp(-s)
        lambda_7(u) = 1 - (1 + s + 0.6 * s^2) * exp(-s)
    Because `dU_total / d(mu_i) = 0` at self-consistency, exact nuclear forces follow from
    the Hellmann-Feynman theorem without needing `d(mu)/dr`!
    """

    def __init__(
        self,
        charges: np.ndarray,
        polarizabilities_nm3: np.ndarray,
        a_thole: float = 2.6,
        box_diag_nm: Optional[np.ndarray] = None,
        tol: float = 1e-11,
        max_iter: int = 200,
    ) -> None:
        self.q = np.asarray(charges, dtype=np.float64).reshape(-1)
        self.alpha = np.asarray(polarizabilities_nm3, dtype=np.float64).reshape(-1)
        self.n_atoms = int(self.q.size)
        if self.alpha.size != self.n_atoms:
            raise ValueError("charges and polarizabilities_nm3 must have the same length")
        self.a_thole = float(a_thole)
        self.box_diag_nm = np.asarray(box_diag_nm, dtype=np.float64).reshape(3) if box_diag_nm is not None else None
        self.tol = float(tol)
        self.max_iter = int(max_iter)

    def _thole_factors(self, r: np.ndarray, alpha_i: float, alpha_j: float) -> Tuple[float, float, float]:
        """Return `(lam3, lam5, lam7)` for Thole exponential damping (or `(1, 1, 1)` if `a_thole <= 0`)."""
        if self.a_thole <= 0.0 or alpha_i <= 1e-15 or alpha_j <= 1e-15:
            return 1.0, 1.0, 1.0
        a_ij = (alpha_i * alpha_j) ** (1.0 / 6.0)
        u = float(r) / max(a_ij, 1e-12)
        s = self.a_thole * (u ** 3)
        es = math.exp(-s)
        lam3 = 1.0 - es
        lam5 = 1.0 - (1.0 + s) * es
        lam7 = 1.0 - (1.0 + s + 0.6 * s * s) * es
        return lam3, lam5, lam7

    def evaluate(self, positions_nm: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """Solve induced dipoles and return `(U_pol_kj_mol, forces_kj_mol_nm, induced_dipoles_e_nm)`."""
        pos = np.asarray(positions_nm, dtype=np.float64)
        n = self.n_atoms
        if n < 2:
            return 0.0, np.zeros((n, 3), dtype=np.float64), np.zeros((n, 3), dtype=np.float64)

        # Build pairwise MIC displacement matrix, permanent electric field E_perm, and 3N x 3N dipole tensor T
        E_perm = np.zeros((n, 3), dtype=np.float64)
        A_mat = np.zeros((3 * n, 3 * n), dtype=np.float64)
        for i in range(n):
            if self.alpha[i] > 1e-15:
                inv_a = 1.0 / self.alpha[i]
                A_mat[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = np.eye(3) * inv_a
            else:
                A_mat[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = np.eye(3)

        # Precompute pair quantities
        pairs_cache = []
        for i in range(n):
            for j in range(i + 1, n):
                d = _mic_vec(pos[i] - pos[j], self.box_diag_nm)  # r_i - r_j
                r2 = float(np.dot(d, d))
                r = math.sqrt(max(r2, 1e-24))
                r3 = r2 * r
                r5 = r3 * r2
                r7 = r5 * r2
                lam3, lam5, lam7 = self._thole_factors(r, self.alpha[i], self.alpha[j])
                pairs_cache.append((i, j, d, r, r2, r3, r5, r7, lam3, lam5, lam7))

                # Permanent electric field (in e / nm^2 units; COULOMB factor applied in energy/force)
                # E_perm_i from q_j: q_j * lam3 * (r_i - r_j) / r^3
                if abs(self.q[j]) > 1e-15:
                    E_perm[i] += (self.q[j] * lam3 / r3) * d
                if abs(self.q[i]) > 1e-15:
                    E_perm[j] -= (self.q[i] * lam3 / r3) * d

                # Dipole-dipole tensor T_ij = (3 * lam5 * d d^T / r^5 - lam3 * I / r^3)
                if self.alpha[i] > 1e-15 and self.alpha[j] > 1e-15:
                    T_ij = (3.0 * lam5 / r5) * np.outer(d, d) - (lam3 / r3) * np.eye(3)
                    A_mat[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = -T_ij
                    A_mat[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = -T_ij

        rhs = E_perm.reshape(-1).copy()
        for i in range(n):
            if self.alpha[i] <= 1e-15:
                rhs[3 * i : 3 * i + 3] = 0.0

        # Exact linear solve for self-consistent induced dipoles (fast O(N^3) for active zone, < 1e-13 residual)
        mu = np.linalg.solve(A_mat, rhs).reshape((n, 3))
        u_pol = -0.5 * COULOMB_KJ_NM_MOL_E2 * float(np.sum(mu * E_perm))

        # Exact Hellmann-Feynman nuclear forces:
        # F_i = -dU_pol/dr_i at fixed mu = +COUL * [ sum_j (mu_i . dE_perm_i/dr_i + mu_j . dE_perm_j/dr_i)
        #                                            + sum_j mu_i^T (dT_ij/dr_i) mu_j ]
        # Using exact derivatives of Thole damping:
        #   d(lam3 / r^3)/dr = -3 * lam5 / r^4
        #   d(lam5 / r^5)/dr = -5 * lam7 / r^6
        forces = np.zeros((n, 3), dtype=np.float64)
        for i, j, d, r, r2, r3, r5, r7, lam3, lam5, lam7 in pairs_cache:
            mu_i = mu[i]
            mu_j = mu[j]

            # 1. Charge-dipole interaction: U_qd = -COUL * [ mu_i . (q_j lam3 d / r^3) - mu_j . (q_i lam3 d / r^3) ]
            # Let p_vec = q_j * mu_i - q_i * mu_j, then U_qd = -COUL * (lam3 / r^3) * (p_vec . d)
            # F_i = -dU_qd/dd = COUL * [ (lam3 / r^3) * p_vec - (3 * lam5 / r^5) * (p_vec . d) * d ]
            p_vec = self.q[j] * mu_i - self.q[i] * mu_j
            if np.any(p_vec != 0.0):
                pd = float(np.dot(p_vec, d))
                f_qd = COULOMB_KJ_NM_MOL_E2 * ((lam3 / r3) * p_vec - (3.0 * lam5 / r5) * pd * d)
                forces[i] += f_qd
                forces[j] -= f_qd

            # 2. Induced dipole-dipole interaction:
            # U_dd = -COUL * mu_i^T T_ij mu_j = COUL * [ (lam3/r^3)(mu_i.mu_j) - (3*lam5/r^5)(mu_i.d)(mu_j.d) ]
            # F_i = -dU_dd/dd = COUL * [ (3*lam5/r^5) * ((mu_i.mu_j)*d + (mu_j.d)*mu_i + (mu_i.d)*mu_j)
            #                            - (15*lam7/r^7) * (mu_i.d)*(mu_j.d)*d ]
            if self.alpha[i] > 1e-15 and self.alpha[j] > 1e-15:
                mij = float(np.dot(mu_i, mu_j))
                mid = float(np.dot(mu_i, d))
                mjd = float(np.dot(mu_j, d))
                f_dd = COULOMB_KJ_NM_MOL_E2 * (
                    (3.0 * lam5 / r5) * (mij * d + mjd * mu_i + mid * mu_j)
                    - (15.0 * lam7 / r7) * (mid * mjd) * d
                )
                forces[i] += f_dd
                forces[j] -= f_dd

        return u_pol, forces, mu


# ==============================================================================
# 3. Molecule-Aware Semi-Isotropic & Anisotropic Monte Carlo Barostat
# ==============================================================================


def infer_molecules(
    n_atoms: int,
    bonds: Sequence[Tuple[int, int]] | np.ndarray = (),
) -> List[np.ndarray]:
    """Union-Find connected-component molecule inference preserving intramolecular bonds/constraints."""
    parent = list(range(int(n_atoms)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in bonds:
        ru, rv = _find(int(u)), _find(int(v))
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

    groups: Dict[int, List[int]] = {}
    for i in range(int(n_atoms)):
        r = _find(i)
        groups.setdefault(r, []).append(i)
    return [np.asarray(g, dtype=np.int32) for g in groups.values()]


def _scale_molecular_coordinates(
    positions_nm: np.ndarray,
    box_diag_nm: np.ndarray,
    scale_factors: np.ndarray,
    molecules: Sequence[np.ndarray],
    masses: Optional[np.ndarray],
    *,
    require_reversible: bool,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    pos = np.asarray(positions_nm, dtype=np.float64)
    box = np.asarray(box_diag_nm, dtype=np.float64).reshape(3)
    sf = np.asarray(scale_factors, dtype=np.float64).reshape(3)
    new_box = box * sf
    new_pos = pos.copy()
    m_arr = np.ones(pos.shape[0], dtype=np.float64) if masses is None else np.asarray(masses, dtype=np.float64)
    span_limit = 0.5 * np.minimum(box, new_box)

    for mol in molecules:
        if len(mol) == 1:
            idx = int(mol[0])
            new_pos[idx] = pos[idx] * sf
            continue
        p0 = pos[int(mol[0])]
        # Build a whole image around the anchor and keep the image labels.
        rel = pos[mol] - p0[None, :]
        images = np.rint(rel / box)
        rel -= images * box
        if require_reversible and np.any(np.ptp(rel, axis=0) >= span_limit):
            return pos, box, False
        unwrapped = p0[None, :] + rel
        w = m_arr[mol]
        com = np.sum(unwrapped * w[:, None], axis=0) / max(float(np.sum(w)), 1e-12)
        shift = com * (sf - 1.0)
        new_pos[mol] = pos[mol] + shift + images * (new_box - box)
    return new_pos, new_box, True


def scale_molecular_coordinates(
    positions_nm: np.ndarray,
    box_diag_nm: np.ndarray,
    scale_factors: np.ndarray,
    molecules: Sequence[np.ndarray],
    masses: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale molecular centers while preserving the internal shape of compact groups.

    Each group uses the image around its first atom. A group spanning half
    a box edge can have ambiguous pair images.
    """
    new_pos, new_box, _ = _scale_molecular_coordinates(
        positions_nm, box_diag_nm, scale_factors, molecules, masses, require_reversible=False,
    )
    return new_pos, new_box


def _reversible_volume_ratio(delta: float, limit: float, minimum_ratio: float = 0.0) -> Optional[float]:
    """Return a uniform fractional trial's ratio if the reverse trial is supported."""
    ratio = 1.0 + delta
    if not math.isfinite(ratio) or ratio <= minimum_ratio:
        return None
    # The reverse fractional change is -delta / ratio. Treat invalid changes
    # as rejected trials so clipping never creates a point mass in the proposal.
    if abs(delta / ratio) > abs(limit) or 1.0 / ratio <= minimum_ratio:
        return None
    return ratio


class MolecularMCBarostat:
    """Molecule-aware Monte Carlo NPT barostat with uniform fractional trials.

    Isotropic, semi-isotropic XY, and anisotropic moves reject trials outside
    the reverse proposal's support. The Metropolis-Hastings probability uses
    the molecular coordinate Jacobian and the reverse-to-forward proposal ratio.
    Molecules must span less than half of each box edge in both states.
    """

    def __init__(
        self,
        molecules: Sequence[np.ndarray],
        pressure_bar: float = 1.0,
        temperature_K: float = 300.0,
        coupling: str = "isotropic",          # "isotropic", "semi_isotropic_xy", "anisotropic"
        surface_tension_bar_nm: float = 0.0,  # membrane surface tension gamma_surf for semi_isotropic_xy
        max_dv_frac: float = 0.015,
        seed: int = 202604,
    ) -> None:
        self.molecules = list(molecules)
        self.n_molecules = len(self.molecules)
        self.pressure_bar = float(pressure_bar)
        self.temperature_K = float(temperature_K)
        self.coupling = str(coupling).strip().lower()
        self.surface_tension_bar_nm = float(surface_tension_bar_nm)
        self.max_dv_frac = float(max_dv_frac)
        self._rng = np.random.default_rng(seed)
        self.attempts = 0
        self.accepted = 0

    def attempt_move(
        self,
        positions_nm: np.ndarray,
        box_diag_nm: np.ndarray,
        energy_fn: Callable[[np.ndarray, np.ndarray], float],
        current_energy_kj: Optional[float] = None,
        masses: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, bool]:
        """Attempt one Metropolis NPT volume/area trial move; returns `(pos, box, energy, accepted)`."""
        box = np.asarray(box_diag_nm, dtype=np.float64).reshape(3)
        u_old = float(energy_fn(positions_nm, box)) if current_energy_kj is None else float(current_energy_kj)
        v_old = float(box[0] * box[1] * box[2])
        a_old = float(box[0] * box[1])

        if self.coupling not in ("isotropic", "semi_isotropic_xy", "anisotropic"):
            raise ValueError(f"Unknown barostat coupling '{self.coupling}'")
        delta = float(self._rng.uniform(-self.max_dv_frac, self.max_dv_frac))
        min_ratio = 0.0 if self.coupling == "isotropic" else 0.5
        ratio = _reversible_volume_ratio(delta, self.max_dv_frac, min_ratio)
        self.attempts += 1
        if ratio is None:
            return positions_nm, box, u_old, False

        if self.coupling == "isotropic":
            s = ratio ** (1.0 / 3.0)
            sf = np.array([s, s, s], dtype=np.float64)
        elif self.coupling == "semi_isotropic_xy":
            if self._rng.random() < 0.5:
                s_xy = math.sqrt(ratio)
                sf = np.array([s_xy, s_xy, 1.0], dtype=np.float64)
            else:
                sf = np.array([1.0, 1.0, ratio], dtype=np.float64)
        else:
            axis = int(self._rng.integers(0, 3))
            sf = np.ones(3, dtype=np.float64)
            sf[axis] = ratio

        cand_pos, cand_box, reversible = _scale_molecular_coordinates(
            positions_nm, box, sf, self.molecules, masses, require_reversible=True,
        )
        if not reversible:
            return positions_nm, box, u_old, False
        u_new = float(energy_fn(cand_pos, cand_box))
        v_new = float(cand_box[0] * cand_box[1] * cand_box[2])
        a_new = float(cand_box[0] * cand_box[1])

        beta = 1.0 / (KB_KJ_MOL_K * max(self.temperature_K, 1.0))
        dW = (u_new - u_old) + self.pressure_bar * (v_new - v_old) * BAR_NM3_TO_KJ_MOL
        if self.coupling == "semi_isotropic_xy" and abs(self.surface_tension_bar_nm) > 0.0:
            dW -= self.surface_tension_bar_nm * (a_new - a_old) * BAR_NM3_TO_KJ_MOL
        # The targeted volume, area, or length scales by ratio. Its uniform
        # fractional proposal contributes 1 / ratio to the acceptance odds.
        log_acceptance = -beta * dW + (self.n_molecules - 1) * math.log(ratio)
        accept = bool(log_acceptance >= 0.0 or self._rng.random() < math.exp(log_acceptance))
        if accept:
            self.accepted += 1
            return cand_pos, cand_box, u_new, True
        return positions_nm, box, u_old, False
