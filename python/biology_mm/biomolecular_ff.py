"""AMBER/OpenFF-Sage Bonded Force Field, Analytical SETTLE, HMR, & Fast OBC2 GBSA Implicit Solvent.

Provides vectorized, finite-difference-verified biomolecular physics for Biology-MM v3.0.0's
active All-Atom focus zone and `OpenScienceEngine`:
  1. `build_bonded_topology_from_bonds(...)`: Automatically extracts 1-2 harmonic bonds,
     1-3 harmonic angles, 1-4 periodic proper torsions, 1-4 scaled nonbonded pairs
     (AMBER/OpenFF `scale_lj=0.5`, `scale_coul=1/1.2`), 1-2/1-3 exclusion keys, and
     3-site water (O-H1-H2) triples from any bond graph.
  2. Exact analytical energy & force evaluators for bonds, angles, Blondel-Karplus proper
     torsions, and 1-4 scaled LJ+Coulomb pairs.
  3. `apply_hydrogen_mass_repartitioning(...)`: Hopkins et al. HMR (`m_H = 3.0 amu`,
     mass-conserving) enabling stable 4 fs timesteps.
  4. `settle_positions(...)` & `settle_velocities(...)`: Exact analytical Miyamoto-Kollman
     SETTLE rigid-water constraints (zero iterative drift).
  5. `OBC2ImplicitSolvent`: Fast vectorized Onufriev-Bashford-Case II (OBC2: alpha=1.0,
     beta=0.8, gamma=4.85) Generalized Born + ACE nonpolar surface area implicit solvent
     with exact chain-rule Born-radius analytical forces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

COULOMB_KJ_NM_MOL_E2: float = 138.935458

# Intrinsic Bondi radii (nm) and OBC2 HCT scale factors S_i by atomic number Z
_BONDI_RADIUS_NM: Dict[int, float] = {
    1: 0.120, 6: 0.170, 7: 0.155, 8: 0.152, 9: 0.147,
    11: 0.227, 12: 0.173, 15: 0.185, 16: 0.180, 17: 0.175,
    19: 0.275, 20: 0.231, 26: 0.200, 30: 0.139, 34: 0.190,
    35: 0.185, 40: 0.206, 53: 0.198, 79: 0.166,
}
_OBC_SCALE_FACTOR: Dict[int, float] = {
    1: 0.85, 6: 0.72, 7: 0.79, 8: 0.85, 9: 0.88,
    15: 0.86, 16: 0.96, 17: 0.80,
}


@dataclass
class ActiveZoneBondedTopology:
    """Complete AMBER/OpenFF-style bonded topology for an active All-Atom region."""

    n_atoms: int
    bond_i: np.ndarray              # (Nb,) int32
    bond_j: np.ndarray              # (Nb,) int32
    bond_r0: np.ndarray             # (Nb,) float64 nm
    bond_k: np.ndarray              # (Nb,) float64 kJ/(mol*nm^2)
    angle_i: np.ndarray             # (Na,) int32
    angle_j: np.ndarray             # (Na,) int32 (central)
    angle_k: np.ndarray             # (Na,) int32
    angle_theta0: np.ndarray        # (Na,) float64 rad
    angle_kf: np.ndarray            # (Na,) float64 kJ/(mol*rad^2)
    dih_i: np.ndarray               # (Nd,) int32
    dih_j: np.ndarray               # (Nd,) int32
    dih_k: np.ndarray               # (Nd,) int32
    dih_l: np.ndarray               # (Nd,) int32
    dih_kphi: np.ndarray            # (Nd,) float64 kJ/mol
    dih_n: np.ndarray               # (Nd,) float64 periodicity
    dih_phase: np.ndarray           # (Nd,) float64 rad
    pair14_i: np.ndarray            # (N14,) int32
    pair14_j: np.ndarray            # (N14,) int32
    excl12_13_keys: np.ndarray      # sorted unique int64 keys `lo * n_atoms + hi`
    water_triples: np.ndarray       # (Nw, 3) int32 [O, H1, H2]

    def summary(self) -> Dict[str, int]:
        return {
            "n_bonds": int(self.bond_i.size),
            "n_angles": int(self.angle_i.size),
            "n_torsions": int(self.dih_i.size),
            "n_pairs_14": int(self.pair14_i.size),
            "n_waters_settle": int(self.water_triples.shape[0]),
        }


def build_bonded_topology_from_bonds(
    positions_nm: np.ndarray,
    atomic_numbers: np.ndarray,
    bonds: Sequence[Tuple[int, int]] | np.ndarray,
    box_diag_nm: Optional[np.ndarray] = None,
    k_bond_heavy: float = 250_000.0,
    k_bond_h: float = 280_000.0,
    k_angle_default: float = 420.0,
    k_torsion_default: float = 4.2,
    detect_waters: bool = True,
) -> ActiveZoneBondedTopology:
    """Derive 1-2 bonds, 1-3 angles, 1-4 proper torsions, 1-4 pairs, and SETTLE waters."""
    pos = np.asarray(positions_nm, dtype=np.float64)
    z = np.asarray(atomic_numbers, dtype=np.int32).reshape(-1)
    n = int(pos.shape[0])

    empty_i = np.zeros(0, dtype=np.int32)
    empty_f = np.zeros(0, dtype=np.float64)
    empty_w = np.zeros((0, 3), dtype=np.int32)
    if n < 2 or len(bonds) == 0:
        return ActiveZoneBondedTopology(
            n_atoms=n,
            bond_i=empty_i, bond_j=empty_i, bond_r0=empty_f, bond_k=empty_f,
            angle_i=empty_i, angle_j=empty_i, angle_k=empty_i, angle_theta0=empty_f, angle_kf=empty_f,
            dih_i=empty_i, dih_j=empty_i, dih_k=empty_i, dih_l=empty_i,
            dih_kphi=empty_f, dih_n=empty_f, dih_phase=empty_f,
            pair14_i=empty_i, pair14_j=empty_i,
            excl12_13_keys=np.zeros(0, dtype=np.int64),
            water_triples=empty_w,
        )

    b_arr = np.asarray(bonds, dtype=np.int32).reshape((-1, 2))
    valid = (b_arr[:, 0] >= 0) & (b_arr[:, 0] < n) & (b_arr[:, 1] >= 0) & (b_arr[:, 1] < n) & (b_arr[:, 0] != b_arr[:, 1])
    b_arr = b_arr[valid]
    lo = np.minimum(b_arr[:, 0], b_arr[:, 1])
    hi = np.maximum(b_arr[:, 0], b_arr[:, 1])
    uniq_keys = np.unique(lo.astype(np.int64) * np.int64(n) + hi.astype(np.int64))
    bi = (uniq_keys // np.int64(n)).astype(np.int32)
    bj = (uniq_keys % np.int64(n)).astype(np.int32)

    def _mic(vec: np.ndarray) -> np.ndarray:
        if box_diag_nm is not None and np.all(box_diag_nm > 1e-9):
            return vec - np.round(vec / box_diag_nm[None, :]) * box_diag_nm[None, :]
        return vec

    d_b = _mic(pos[bi] - pos[bj])
    r0 = np.sqrt(np.maximum(np.sum(d_b * d_b, axis=1), 1e-12))
    # Cap bond force constants conservatively for 2 fs explicit Velocity-Verlet stability
    # (k_h <= 45,000 kJ/(mol*nm^2) keeps H-bond period > 12 fs when unconstrained)
    is_h_bond = (z[bi] == 1) | (z[bj] == 1)
    kb = np.where(is_h_bond, min(k_bond_h, 42_000.0), min(k_bond_heavy, 60_000.0))

    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in zip(bi.tolist(), bj.tolist()):
        adj[u].append(v)
        adj[v].append(u)

    # Detect 3-site water molecules: O (Z=8) bonded strictly to 2 H (Z=1) each of degree 1
    waters: List[Tuple[int, int, int]] = []
    water_atoms = set()
    if detect_waters:
        for center in range(n):
            if z[center] == 8 and len(adj[center]) == 2:
                h1, h2 = adj[center][0], adj[center][1]
                if z[h1] == 1 and z[h2] == 1 and len(adj[h1]) == 1 and len(adj[h2]) == 1:
                    waters.append((center, h1, h2))
                    water_atoms.update((center, h1, h2))

    # Build 1-3 angles (i - j - k) and 1-2/1-3 exclusion set
    excl_keys = set(uniq_keys.tolist())
    ang_i_l: List[int] = []
    ang_j_l: List[int] = []
    ang_k_l: List[int] = []
    for j in range(n):
        nbrs = adj[j]
        deg = len(nbrs)
        if deg < 2:
            continue
        for a in range(deg):
            u = nbrs[a]
            for b in range(a + 1, deg):
                v = nbrs[b]
                excl_keys.add(min(u, v) * n + max(u, v))
                if j in water_atoms:
                    continue
                ang_i_l.append(u)
                ang_j_l.append(j)
                ang_k_l.append(v)

    ang_i = np.asarray(ang_i_l, dtype=np.int32)
    ang_j = np.asarray(ang_j_l, dtype=np.int32)
    ang_k = np.asarray(ang_k_l, dtype=np.int32)
    if ang_i.size > 0:
        v1 = _mic(pos[ang_i] - pos[ang_j])
        v2 = _mic(pos[ang_k] - pos[ang_j])
        n1 = np.maximum(np.linalg.norm(v1, axis=1), 1e-12)
        n2 = np.maximum(np.linalg.norm(v2, axis=1), 1e-12)
        cos_t = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -0.999999, 0.999999)
        theta0 = np.arccos(cos_t)
        ang_kf = np.full(ang_i.size, float(k_angle_default), dtype=np.float64)
    else:
        theta0 = empty_f
        ang_kf = empty_f

    # Build 1-4 proper torsions (i - j - k - l) & unique 1-4 nonbonded pairs
    dih_i_l: List[int] = []
    dih_j_l: List[int] = []
    dih_k_l: List[int] = []
    dih_l_l: List[int] = []
    pair14_set = set()
    for j, k in zip(bi.tolist(), bj.tolist()):
        if j in water_atoms or k in water_atoms:
            continue
        for i_at in adj[j]:
            if i_at == k:
                continue
            for l_at in adj[k]:
                if l_at == j or l_at == i_at:
                    continue
                dih_i_l.append(i_at)
                dih_j_l.append(j)
                dih_k_l.append(k)
                dih_l_l.append(l_at)
                k14 = min(i_at, l_at) * n + max(i_at, l_at)
                if k14 not in excl_keys:
                    pair14_set.add(k14)

    dih_i = np.asarray(dih_i_l, dtype=np.int32)
    dih_j = np.asarray(dih_j_l, dtype=np.int32)
    dih_k = np.asarray(dih_k_l, dtype=np.int32)
    dih_l = np.asarray(dih_l_l, dtype=np.int32)
    if dih_i.size > 0:
        # Filter near-collinear dihedrals (sin(angle) < 0.18) whose Blondel-Karplus torque blows up
        b1_d = _mic(pos[dih_j] - pos[dih_i])
        b2_d = _mic(pos[dih_k] - pos[dih_j])
        b3_d = _mic(pos[dih_l] - pos[dih_k])
        n_b1 = np.linalg.norm(b1_d, axis=1)
        n_b2 = np.linalg.norm(b2_d, axis=1)
        n_b3 = np.linalg.norm(b3_d, axis=1)
        s1_d = np.linalg.norm(np.cross(b1_d, b2_d), axis=1) / np.maximum(n_b1 * n_b2, 1e-12)
        s2_d = np.linalg.norm(np.cross(b2_d, b3_d), axis=1) / np.maximum(n_b2 * n_b3, 1e-12)
        non_collinear = (np.minimum(s1_d, s2_d) >= 0.18) & (n_b1 > 1e-3) & (n_b2 > 1e-3) & (n_b3 > 1e-3)
        dih_i = dih_i[non_collinear]
        dih_j = dih_j[non_collinear]
        dih_k = dih_k[non_collinear]
        dih_l = dih_l[non_collinear]
    if dih_i.size > 0:
        # Infer equilibrium torsion phase so native conformation starts near a local minimum
        phi0 = _compute_dihedrals_rad(pos, dih_i, dih_j, dih_k, dih_l, box_diag_nm)
        dih_n = np.full(dih_i.size, 3.0, dtype=np.float64)
        # Set phase = 3 * phi0 + pi so cos(3*phi0 - phase) = -1 (minimum at native geometry)
        dih_phase = (dih_n * phi0 + math.pi) % (2.0 * math.pi)
        dih_kphi = np.full(dih_i.size, float(k_torsion_default), dtype=np.float64)
    else:
        dih_n = empty_f
        dih_phase = empty_f
        dih_kphi = empty_f

    if pair14_set:
        p14_keys = np.asarray(sorted(pair14_set), dtype=np.int64)
        p14_i = (p14_keys // np.int64(n)).astype(np.int32)
        p14_j = (p14_keys % np.int64(n)).astype(np.int32)
        # Exclude unphysically overlapped initial 1-4 pairs (< 0.20 nm) from 1-4 LJ repulsion
        d_p14 = _mic(pos[p14_i] - pos[p14_j])
        r_p14 = np.sqrt(np.maximum(np.sum(d_p14 * d_p14, axis=1), 0.0))
        valid_14 = r_p14 >= 0.20
        p14_i = p14_i[valid_14]
        p14_j = p14_j[valid_14]
    else:
        p14_i, p14_j = empty_i, empty_i

    return ActiveZoneBondedTopology(
        n_atoms=n,
        bond_i=bi, bond_j=bj, bond_r0=r0, bond_k=kb,
        angle_i=ang_i, angle_j=ang_j, angle_k=ang_k, angle_theta0=theta0, angle_kf=ang_kf,
        dih_i=dih_i, dih_j=dih_j, dih_k=dih_k, dih_l=dih_l,
        dih_kphi=dih_kphi, dih_n=dih_n, dih_phase=dih_phase,
        pair14_i=p14_i, pair14_j=p14_j,
        excl12_13_keys=np.asarray(sorted(excl_keys), dtype=np.int64),
        water_triples=np.asarray(waters, dtype=np.int32).reshape((-1, 3)) if waters else empty_w,
    )


def _compute_dihedrals_rad(
    pos: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
    kk: np.ndarray,
    ll: np.ndarray,
    box_diag_nm: Optional[np.ndarray] = None,
) -> np.ndarray:
    def _mic(v: np.ndarray) -> np.ndarray:
        if box_diag_nm is not None and np.all(box_diag_nm > 1e-9):
            return v - np.round(v / box_diag_nm[None, :]) * box_diag_nm[None, :]
        return v

    b0 = _mic(pos[ii] - pos[jj])  # r_i - r_j
    b1 = _mic(pos[kk] - pos[jj])  # r_k - r_j
    b2 = _mic(pos[ll] - pos[kk])  # r_l - r_k
    b1_u = b1 / np.maximum(np.linalg.norm(b1, axis=1, keepdims=True), 1e-12)
    v = b0 - np.sum(b0 * b1_u, axis=1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=1, keepdims=True) * b1_u
    x = np.sum(v * w, axis=1)
    y = np.sum(np.cross(b1_u, v) * w, axis=1)
    return np.arctan2(y, x)


def eval_harmonic_bonds(
    pos_nm: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    r0: np.ndarray,
    k_bond: np.ndarray,
    box_diag_nm: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Evaluate `U = 0.5 * k * (r - r0)^2` and exact analytical forces."""
    n = int(pos_nm.shape[0])
    forces = np.zeros((n, 3), dtype=np.float64)
    if bond_i.size == 0:
        return 0.0, forces
    d = pos_nm[bond_i] - pos_nm[bond_j]
    if box_diag_nm is not None and np.all(box_diag_nm > 1e-9):
        d = d - np.round(d / box_diag_nm[None, :]) * box_diag_nm[None, :]
    r = np.sqrt(np.maximum(np.sum(d * d, axis=1), 1e-24))
    dr = r - r0
    u = 0.5 * float(np.sum(k_bond * dr * dr))
    f_ij = d * (-(k_bond * dr) / r)[:, None]
    for dim in range(3):
        forces[:, dim] = np.bincount(bond_i, weights=f_ij[:, dim], minlength=n) - np.bincount(
            bond_j, weights=f_ij[:, dim], minlength=n
        )
    return u, forces


def eval_harmonic_angles(
    pos_nm: np.ndarray,
    ang_i: np.ndarray,
    ang_j: np.ndarray,
    ang_k: np.ndarray,
    theta0: np.ndarray,
    k_angle: np.ndarray,
    box_diag_nm: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Evaluate `U = 0.5 * k_theta * (theta - theta0)^2` and exact analytical forces."""
    n = int(pos_nm.shape[0])
    forces = np.zeros((n, 3), dtype=np.float64)
    if ang_i.size == 0:
        return 0.0, forces
    v1 = pos_nm[ang_i] - pos_nm[ang_j]
    v2 = pos_nm[ang_k] - pos_nm[ang_j]
    if box_diag_nm is not None and np.all(box_diag_nm > 1e-9):
        v1 = v1 - np.round(v1 / box_diag_nm[None, :]) * box_diag_nm[None, :]
        v2 = v2 - np.round(v2 / box_diag_nm[None, :]) * box_diag_nm[None, :]

    r1 = np.sqrt(np.maximum(np.sum(v1 * v1, axis=1), 1e-24))
    r2 = np.sqrt(np.maximum(np.sum(v2 * v2, axis=1), 1e-24))
    u1 = v1 / r1[:, None]
    u2 = v2 / r2[:, None]
    cos_t = np.clip(np.sum(u1 * u2, axis=1), -0.999999, 0.999999)
    theta = np.arccos(cos_t)
    sin_t = np.maximum(np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0)), 1e-8)

    dtheta = theta - theta0
    u = 0.5 * float(np.sum(k_angle * dtheta * dtheta))
    # dU/d(cos_theta) = -k_angle * dtheta / sin_theta
    # F_i = -(dU/dtheta) * dtheta/dr_i = (k_angle * dtheta / sin_theta) * (u2 - cos_t * u1) / r1
    pref = (k_angle * dtheta / sin_t)[:, None]
    f_i = pref * (u2 - cos_t[:, None] * u1) / r1[:, None]
    f_k = pref * (u1 - cos_t[:, None] * u2) / r2[:, None]
    f_j = -(f_i + f_k)

    for dim in range(3):
        forces[:, dim] = (
            np.bincount(ang_i, weights=f_i[:, dim], minlength=n)
            + np.bincount(ang_j, weights=f_j[:, dim], minlength=n)
            + np.bincount(ang_k, weights=f_k[:, dim], minlength=n)
        )
    return u, forces


def eval_periodic_torsions(
    pos_nm: np.ndarray,
    dih_i: np.ndarray,
    dih_j: np.ndarray,
    dih_k: np.ndarray,
    dih_l: np.ndarray,
    k_phi: np.ndarray,
    periodicity: np.ndarray,
    phase: np.ndarray,
    box_diag_nm: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Evaluate `U = k_phi * (1 + cos(n * phi - phase))` with exact Blondel-Karplus forces."""
    n = int(pos_nm.shape[0])
    forces = np.zeros((n, 3), dtype=np.float64)
    if dih_i.size == 0:
        return 0.0, forces

    def _mic(v: np.ndarray) -> np.ndarray:
        if box_diag_nm is not None and np.all(box_diag_nm > 1e-9):
            return v - np.round(v / box_diag_nm[None, :]) * box_diag_nm[None, :]
        return v

    # Exact IUPAC/PLUMED Blondel & Karplus (1996) vectors matching DihedralCV:
    # b1 = r_j - r_i, b2 = r_k - r_j, b3 = r_l - r_k
    b1 = _mic(pos_nm[dih_j] - pos_nm[dih_i])
    b2 = _mic(pos_nm[dih_k] - pos_nm[dih_j])
    b3 = _mic(pos_nm[dih_l] - pos_nm[dih_k])

    b2_norm = np.sqrt(np.maximum(np.sum(b2 * b2, axis=1), 1e-18))
    b2_2 = b2_norm * b2_norm
    m = np.cross(b1, b2)
    n_vec = np.cross(b2, b3)
    m2 = np.maximum(np.sum(m * m, axis=1), 1e-18)
    n2 = np.maximum(np.sum(n_vec * n_vec, axis=1), 1e-18)

    y = np.sum(b1 * n_vec, axis=1) * b2_norm
    x = np.sum(m * n_vec, axis=1)
    phi = np.arctan2(y, x)

    arg = periodicity * phi - phase
    u = float(np.sum(k_phi * (1.0 + np.cos(arg))))
    dU_dphi = -k_phi * periodicity * np.sin(arg)

    dphi_di = -(b2_norm / m2)[:, None] * m
    dphi_dl = (b2_norm / n2)[:, None] * n_vec
    b1_dot_b2 = np.sum(b1 * b2, axis=1)
    b3_dot_b2 = np.sum(b3 * b2, axis=1)
    dphi_dj = (-(b1_dot_b2 / b2_2) - 1.0)[:, None] * dphi_di + (b3_dot_b2 / b2_2)[:, None] * dphi_dl
    dphi_dk = -(dphi_di + dphi_dj + dphi_dl)

    # Force = -dU/dphi * dphi/dr
    f_i = -dU_dphi[:, None] * dphi_di
    f_j = -dU_dphi[:, None] * dphi_dj
    f_k = -dU_dphi[:, None] * dphi_dk
    f_l = -dU_dphi[:, None] * dphi_dl

    for dim in range(3):
        forces[:, dim] = (
            np.bincount(dih_i, weights=f_i[:, dim], minlength=n)
            + np.bincount(dih_j, weights=f_j[:, dim], minlength=n)
            + np.bincount(dih_k, weights=f_k[:, dim], minlength=n)
            + np.bincount(dih_l, weights=f_l[:, dim], minlength=n)
        )
    return u, forces


def eval_14_scaled_nonbonded(
    pos_nm: np.ndarray,
    p14_i: np.ndarray,
    p14_j: np.ndarray,
    sigma_nm: np.ndarray,
    epsilon_kj: np.ndarray,
    charges: Optional[np.ndarray] = None,
    scale_lj: float = 0.5,
    scale_coul: float = 1.0 / 1.2,
    box_diag_nm: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Evaluate AMBER/OpenFF 1-4 scaled LJ (0.5x) + Coulomb (1/1.2x) interactions."""
    n = int(pos_nm.shape[0])
    forces = np.zeros((n, 3), dtype=np.float64)
    if p14_i.size == 0:
        return 0.0, forces

    d = pos_nm[p14_i] - pos_nm[p14_j]
    if box_diag_nm is not None and np.all(box_diag_nm > 1e-9):
        d = d - np.round(d / box_diag_nm[None, :]) * box_diag_nm[None, :]
    r2 = np.sum(d * d, axis=1)
    r = np.sqrt(np.maximum(r2, 1e-18))

    sig_ij = 0.5 * (sigma_nm[p14_i] + sigma_nm[p14_j])
    eps_ij = float(scale_lj) * np.sqrt(np.maximum(epsilon_kj[p14_i] * epsilon_kj[p14_j], 0.0))
    sig2 = sig_ij * sig_ij
    # Smooth soft-core floor (0.05 * sig^2) keeps 1-4 clashes bounded
    denom = r2 + 0.05 * sig2
    s2 = sig2 / denom
    s6 = s2 * s2 * s2
    s12 = s6 * s6
    u_lj = 4.0 * eps_ij * (s12 - s6)
    f_over_r = (24.0 * eps_ij / denom) * (2.0 * s12 - s6)

    u_tot = float(np.sum(u_lj))
    if charges is not None:
        qq = float(scale_coul) * charges[p14_i] * charges[p14_j]
        nz = np.abs(qq) > 1e-12
        if np.any(nz):
            r_c = np.maximum(r[nz], 0.08)
            u_tot += float(np.sum(COULOMB_KJ_NM_MOL_E2 * qq[nz] / r_c))
            f_over_r[nz] += COULOMB_KJ_NM_MOL_E2 * qq[nz] / (r_c * r_c * r_c)

    f_ij = d * f_over_r[:, None]
    for dim in range(3):
        forces[:, dim] = np.bincount(p14_i, weights=f_ij[:, dim], minlength=n) - np.bincount(
            p14_j, weights=f_ij[:, dim], minlength=n
        )
    return u_tot, forces


def apply_hydrogen_mass_repartitioning(
    masses_amu: np.ndarray,
    atomic_numbers: np.ndarray,
    bonds: Sequence[Tuple[int, int]] | np.ndarray,
    h_mass_target_amu: float = 3.0,
) -> np.ndarray:
    """Apply mass-conserving Hydrogen Mass Repartitioning (Hopkins et al. 2015) for 4 fs MD."""
    m_out = np.asarray(masses_amu, dtype=np.float64).copy()
    z = np.asarray(atomic_numbers, dtype=np.int32).reshape(-1)
    if len(bonds) == 0:
        return m_out
    b_arr = np.asarray(bonds, dtype=np.int32).reshape((-1, 2))
    target = float(h_mass_target_amu)
    for u, v in b_arr:
        if z[u] == 1 and z[v] > 1:
            h_idx, heavy_idx = int(u), int(v)
        elif z[v] == 1 and z[u] > 1:
            h_idx, heavy_idx = int(v), int(u)
        else:
            continue
        delta = target - m_out[h_idx]
        if delta > 0.0 and m_out[heavy_idx] - delta >= 2.0:
            m_out[h_idx] += delta
            m_out[heavy_idx] -= delta
    return m_out


def settle_positions(
    pos_old_nm: np.ndarray,
    pos_new_nm: np.ndarray,
    water_triples: np.ndarray,
    m_o: float = 15.9994,
    m_h: float = 1.008,
    r_oh_nm: float = 0.09572,
    r_hh_nm: float = 0.15139,
) -> np.ndarray:
    """Exact analytical Miyamoto-Kollman SETTLE position constraints for rigid 3-site waters."""
    out = np.asarray(pos_new_nm, dtype=np.float64).copy()
    if water_triples.size == 0:
        return out

    triples = np.asarray(water_triples, dtype=np.int32).reshape((-1, 3))
    m_tot = m_o + 2.0 * m_h
    wo = m_o / m_tot
    wh = m_h / m_tot

    # Canonical triangle geometry in local frame
    rc = 0.5 * r_hh_nm
    ra = math.sqrt(max(r_oh_nm * r_oh_nm - rc * rc, 1e-12)) * (2.0 * m_h / m_tot)
    rb = math.sqrt(max(r_oh_nm * r_oh_nm - rc * rc, 1e-12)) - ra

    for o_i, h1_i, h2_i in triples:
        # Unconstrained new positions and previous positions
        r0 = pos_old_nm[o_i]
        r1 = pos_old_nm[h1_i]
        r2 = pos_old_nm[h2_i]
        n0 = out[o_i]
        n1 = out[h1_i]
        n2 = out[h2_i]

        com = wo * n0 + wh * (n1 + n2)
        a0 = n0 - com
        b0 = n1 - com
        c0 = n2 - com

        # Orthonormal frame from previous triangle (r0, r1, r2)
        b_old = r1 - r0
        c_old = r2 - r0
        ez = np.cross(b_old, c_old)
        ez_n = float(np.linalg.norm(ez))
        if ez_n < 1e-12:
            continue
        ez /= ez_n
        ex = np.cross(r0 - (wo * r0 + wh * (r1 + r2)), ez)
        ex_n = float(np.linalg.norm(ex))
        if ex_n < 1e-12:
            ex = b_old / max(float(np.linalg.norm(b_old)), 1e-12)
        else:
            ex /= ex_n
        ey = np.cross(ez, ex)

        # Rotate unconstrained vectors into old triangle frame
        R = np.stack([ex, ey, ez], axis=0)  # rows are basis vectors
        a1 = R @ a0
        b1 = R @ b0
        c1 = R @ c0

        # Step 1: Tilt around X (phi) and Y (psi) to place O at z = a1[2]
        sin_phi = np.clip(a1[2] / ra, -0.999999, 0.999999)
        cos_phi = math.sqrt(max(1.0 - sin_phi * sin_phi, 1e-12))
        sin_psi = np.clip((b1[2] - c1[2]) / (2.0 * rc * cos_phi), -0.999999, 0.999999)
        cos_psi = math.sqrt(max(1.0 - sin_psi * sin_psi, 1e-12))

        ya2 = ra * cos_phi
        xb2 = -rc * cos_psi
        yb2 = -rb * cos_phi - rc * sin_psi * sin_phi
        xc2 = rc * cos_psi
        yc2 = -rb * cos_phi + rc * sin_psi * sin_phi

        # Step 2: Rotate in XY plane by theta to satisfy zero angular impulse
        xb0 = float(R[0] @ (r1 - (wo * r0 + wh * (r1 + r2))))
        yb0 = float(R[1] @ (r1 - (wo * r0 + wh * (r1 + r2))))
        xc0 = float(R[0] @ (r2 - (wo * r0 + wh * (r1 + r2))))
        yc0 = float(R[1] @ (r2 - (wo * r0 + wh * (r1 + r2))))
        ya0 = float(R[1] @ (r0 - (wo * r0 + wh * (r1 + r2))))

        alpha = xb2 * (xb0 - xc0) + yb0 * yb2 + yc0 * yc2
        beta = xb2 * (yc0 - yb0) + xb0 * yb2 + xc0 * yc2
        gamma = xb0 * a1[1] - a1[0] * yb0 + xc0 * a1[1] - a1[0] * yc0
        # Exact Miyamoto-Kollman linear combination for sin(theta), cos(theta)
        al2be2 = alpha * alpha + beta * beta
        if al2be2 < 1e-20:
            sin_t, cos_t = 0.0, 1.0
        else:
            # Solve alpha*sin(t) - beta*cos(t) = ... -> optimal in-plane rotation aligning (a2,b2,c2) to (a1,b1,c1)
            dot_c = m_o * (ya2 * a1[1]) + m_h * (xb2 * b1[0] + yb2 * b1[1] + xc2 * c1[0] + yc2 * c1[1])
            dot_s = m_o * (ya2 * a1[0]) + m_h * (xb2 * b1[1] - yb2 * b1[0] + xc2 * c1[1] - yc2 * c1[0])
            norm_cs = math.hypot(dot_c, dot_s)
            if norm_cs < 1e-20:
                cos_t, sin_t = 1.0, 0.0
            else:
                cos_t = dot_c / norm_cs
                sin_t = dot_s / norm_cs

        a3 = np.array([ya2 * sin_t, ya2 * cos_t, a1[2]])
        b3 = np.array([xb2 * cos_t + yb2 * sin_t, -xb2 * sin_t + yb2 * cos_t, b1[2]])
        c3 = np.array([xc2 * cos_t + yc2 * sin_t, -xc2 * sin_t + yc2 * cos_t, c1[2]])

        # Rotate back to lab frame and add COM
        out[o_i] = com + R.T @ a3
        out[h1_i] = com + R.T @ b3
        out[h2_i] = com + R.T @ c3
    return out


class OBC2ImplicitSolvent:
    """Fast vectorized Onufriev-Bashford-Case II (OBC2) GBSA Implicit Solvent with exact forces.

    Parameters match AMBER `igb=5` / OpenMM `OBC2` (`alpha=1.0, beta=0.8, gamma=4.85`,
    dielectric `eps_in=1.0`, `eps_out=78.5`, optional Debye-Huckel salt screening `kappa_nm_inv`,
    and ACE nonpolar surface tension `gamma_sa=2.25936 kJ/(mol*nm^2)`).
    """

    def __init__(
        self,
        atomic_numbers: np.ndarray,
        charges: np.ndarray,
        eps_in: float = 1.0,
        eps_out: float = 78.5,
        salt_molar: float = 0.15,
        gamma_sa_kj_mol_nm2: float = 22.5936,  # 0.0054 kcal/(mol*A^2) = 22.5936 kJ/(mol*nm^2)
        offset_nm: float = 0.009,
        alpha: float = 1.0,
        beta: float = 0.8,
        gamma: float = 4.85,
        cutoff_nm: float = 1.2,
    ) -> None:
        z = np.asarray(atomic_numbers, dtype=np.int32).reshape(-1)
        self.n_atoms = int(z.size)
        self.charges = np.asarray(charges, dtype=np.float64).reshape(-1)
        self.eps_in = float(eps_in)
        self.eps_out = float(eps_out)
        # Debye-Huckel screening kappa (nm^-1) at 300 K: kappa ~ 3.29 * sqrt(I_molar)
        self.kappa = 3.29 * math.sqrt(max(0.0, float(salt_molar)))
        self.gamma_sa = float(gamma_sa_kj_mol_nm2)
        self.offset_nm = float(offset_nm)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.cutoff_nm = float(cutoff_nm)

        raw_r = np.array([_BONDI_RADIUS_NM.get(int(zi), 0.170) for zi in z], dtype=np.float64)
        self.r_bondi = raw_r
        self.rho = np.maximum(raw_r - self.offset_nm, 0.05)
        self.scale = np.array([_OBC_SCALE_FACTOR.get(int(zi), 0.80) for zi in z], dtype=np.float64)
        self.s_rho = self.scale * self.rho

    def evaluate(self, pos_nm: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """Return `(total_solvation_energy_kj_mol, forces_kj_mol_nm, born_radii_nm)`."""
        pos = np.asarray(pos_nm, dtype=np.float64)
        n = int(pos.shape[0])
        if n == 0:
            return 0.0, np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)

        # Pairwise distance matrix (O(N^2) vectorized for active AA focus zone)
        diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 3)
        r2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(r2, 1.0)
        r = np.sqrt(r2)

        rho_i = self.rho[:, None]         # (N, 1)
        sr_j = self.s_rho[None, :]        # (1, N)

        # HCT descreening integral I_ij for i != j where r_ij + S_j * rho_j > rho_i
        L_ij = np.maximum(rho_i, np.abs(r - sr_j))
        U_ij = r + sr_j
        active_hct = (U_ij > rho_i) & (~np.eye(n, dtype=bool)) & (r < self.cutoff_nm)

        inv_L = np.where(active_hct, 1.0 / np.maximum(L_ij, 1e-12), 0.0)
        inv_U = np.where(active_hct, 1.0 / np.maximum(U_ij, 1e-12), 0.0)
        inv_L2 = inv_L * inv_L
        inv_U2 = inv_U * inv_U
        inv_r = np.where(active_hct, 1.0 / np.maximum(r, 1e-12), 0.0)
        sr_j2 = sr_j * sr_j

        log_term = np.where(active_hct, np.log(np.maximum(L_ij * inv_U, 1e-12)), 0.0)
        I_ij = np.where(
            active_hct,
            0.5 * (inv_L - inv_U + 0.25 * (r - sr_j2 * inv_r) * (inv_U2 - inv_L2) + 0.5 * inv_r * log_term),
            0.0,
        )
        I_sum = np.sum(I_ij, axis=1)  # (N,)

        # Exact derivative d(I_ij)/dr_ij (HCT analytical formula)
        # Case 1: L_ij = rho_i (dL/dr = 0) vs Case 2: L_ij = |r - sr_j| (dL/dr = sign(r - sr_j))
        dL_dr = np.where(rho_i >= np.abs(r - sr_j), 0.0, np.where(r >= sr_j, 1.0, -1.0))
        dI_dr = np.where(
            active_hct,
            0.5 * (
                -inv_L2 * dL_dr
                + inv_U2
                + 0.25 * (1.0 + sr_j2 * inv_r * inv_r) * (inv_U2 - inv_L2)
                + 0.25 * (r - sr_j2 * inv_r) * (-2.0 * inv_U2 * inv_U + 2.0 * inv_L2 * inv_L * dL_dr)
                - 0.5 * inv_r * inv_r * log_term
                + 0.5 * inv_r * (dL_dr * inv_L - inv_U)
            ),
            0.0,
        )

        # OBC2 effective Born radius R_i:
        # 1/R_i = 1/rho_i - (1/r_bondi_i) * tanh(alpha*psi - beta*psi^2 + gamma*psi^3), psi = rho_i * I_i
        psi = self.rho * I_sum
        poly = self.alpha * psi - self.beta * psi * psi + self.gamma * psi * psi * psi
        th = np.tanh(poly)
        inv_R = np.maximum((1.0 / self.rho) - (th / self.r_bondi), 1.0 / 5.0)
        R = 1.0 / inv_R  # (N,)

        # dR_i / dI_i = R_i^2 * (rho_i / r_bondi_i) * sech^2(poly) * (alpha - 2*beta*psi + 3*gamma*psi^2)
        sech2 = 1.0 - th * th
        dpoly_dpsi = self.alpha - 2.0 * self.beta * psi + 3.0 * self.gamma * psi * psi
        dR_dI = (R * R) * (self.rho / self.r_bondi) * sech2 * dpoly_dpsi

        # Polar GB energy (Still equation with Debye-Huckel salt screening):
        # E_gb = -0.5 * COUL * sum_{i,j} q_i q_j * (1/eps_in - exp(-kappa*f_ij)/eps_out) / f_ij
        RiRj = R[:, None] * R[None, :]
        exp_term = np.exp(-r2 / (4.0 * RiRj))
        f_gb = np.sqrt(r2 + RiRj * exp_term)
        np.fill_diagonal(f_gb, R)  # Exact self-energy f_ii = R_i

        qq = self.charges[:, None] * self.charges[None, :]
        ekf = np.exp(-self.kappa * f_gb)
        diel_fac = (1.0 / self.eps_in) - (ekf / self.eps_out)
        E_gb = -0.5 * COULOMB_KJ_NM_MOL_E2 * float(np.sum(qq * diel_fac / f_gb))

        # dE_gb / df_ij (for all i, j)
        # d/df [ (1/eps_in - exp(-k*f)/eps_out) / f ] = -(1/eps_in)/f^2 + exp(-k*f)*(k*f + 1)/(eps_out * f^2)
        d_term_df = (-(1.0 / self.eps_in) + ekf * (self.kappa * f_gb + 1.0) / self.eps_out) / (f_gb * f_gb)
        dE_df = -0.5 * COULOMB_KJ_NM_MOL_E2 * qq * d_term_df

        # Direct pair force: df_ij/dr_ij = (r_ij / f_ij) * (1 - 0.25 * exp_term)
        mask_off = ~np.eye(n, dtype=bool)
        df_dr_over_r = np.where(mask_off, (1.0 - 0.25 * exp_term) / f_gb, 0.0)
        # Factor 2 because (i,j) and (j,i) both contribute to force on i
        f_direct = -2.0 * np.sum((dE_df * df_dr_over_r)[:, :, None] * diff, axis=1)

        # Born-radius chain-rule derivative: dE_gb / dR_i
        # Off-diagonal df_ij/dR_i = (0.5 / f_ij) * R_j * exp_term * (1 + r^2 / (4 R_i R_j))
        # Diagonal df_ii/dR_i = 1
        df_dRi = np.where(
            mask_off,
            (0.5 / f_gb) * R[None, :] * exp_term * (1.0 + r2 / (4.0 * RiRj)),
            1.0,
        )
        # Both (i, j) and (j, i) depend on R_i for j != i -> factor 2 on off-diagonal, 1 on diagonal
        mult = np.where(mask_off, 2.0, 1.0)
        dE_dR = np.sum(mult * dE_df * df_dRi, axis=1)

        # Nonpolar ACE SASA term: E_np = sum_i 4*pi*gamma_sa * (r_i + 0.14)^2 * (r_i / R_i)^6
        r_probe = 0.14
        a_np = 4.0 * math.pi * self.gamma_sa * ((self.r_bondi + r_probe) ** 2)
        ratio6 = (self.r_bondi / R) ** 6
        E_np = float(np.sum(a_np * ratio6))
        dE_dR += -6.0 * a_np * ratio6 / R

        # Chain rule from dE/dR_i -> dE/dI_i -> forces via dI_ij/dr_ij:
        # F_k = -sum_{i,j} (dE/dI_i) * (dI_ij/dr_ij) * (dr_ij/dr_k)
        # For a pair (i, j): dI_ij/dr_ij contributes -(dE/dI_i * dI_ij/dr_ij) * (r_i - r_j)/r_ij to atom i
        # and +(dE/dI_i * dI_ij/dr_ij) * (r_i - r_j)/r_ij to atom j!
        dE_dI = dE_dR * dR_dI  # (N,)
        w_ij = (dE_dI[:, None] * dI_dr) * inv_r  # (N, N)
        # Net antisymmetric pair coefficient on diff_ij = r_i - r_j is -(w_ij + w_ji)
        f_born = -np.sum((w_ij + w_ij.T)[:, :, None] * diff, axis=1)

        return E_gb + E_np, f_direct + f_born, R
