"""OpenMM Alchemical Free Energy Pipeline: Rocklin Corrections, Boresch Restraints, ABFE & RBFE HREX/MBAR.

Provides genuine physics-based alchemical free energy calculations:
  1. `rocklin_charge_correction_kj_mol`: Analytical Rocklin et al. (2013) PME finite-size
     correction for charged ligands (Wigner self-energy, undersolvation, RIP/discrete-solvent).
  2. `select_boresch_anchors` & `add_boresch_restraints`: Non-collinear 6-DOF Boresch (2003)
     protein-ligand restraint selection, OpenMM `CustomCompoundBondForce` attachment, and
     analytical standard-state release free energy.
  3. `build_alchemical_abfe_system`: Exact OpenMM PME ABFE decoupling system with `lambda_elec`,
     Beutler soft-core `lambda_sterics`, and optional `lambda_restraint`.
  4. `build_hybrid_rbfe_system`: Hybrid/dual-topology OpenMM PME RBFE transformation system
     (`A <-> B` via `lambda_elec` and `lambda_sterics`) in explicit TIP3P water or complex.
  5. `run_hrex_leg`, `run_abfe_cycle`, `run_rbfe_ddg_cycle`: Multi-state Hamiltonian Replica
     Exchange (HREX) driver with MBAR free-energy + phase-space overlap estimation.
  6. `solve_perturbation_network_mle`: Weighted least-squares / MLE cycle-closure solver for
     RBFE perturbation graphs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .drug_discovery import (
    COULOMB_KJ_NM_MOL_E2,
    KB_KJ_MOL_K,
    boresch_restraint_free_energy_kj_mol,
)
from .phase5_alchemical import estimate_mbar

KCAL_IN_KJ: float = 4.184


@dataclass(frozen=True)
class BoreschAnchors:
    """Six-DOF Boresch restraint anchors and equilibrium geometry."""

    protein_anchors: Tuple[int, int, int]  # (p0, p1, p2) where p0 is closest to l0
    ligand_anchors: Tuple[int, int, int]  # (l0, l1, l2)
    r0_nm: float
    thetaA_rad: float  # angle(p1, p0, l0)
    thetaB_rad: float  # angle(p0, l0, l1)
    phiA_rad: float  # dihedral(p2, p1, p0, l0)
    phiB_rad: float  # dihedral(p1, p0, l0, l1)
    phiC_rad: float  # dihedral(p0, l0, l1, l2)


def _select_openmm_platform(platform: str = "auto"):
    import openmm as mm

    req = str(platform).strip()
    if req.lower() != "auto":
        return mm.Platform.getPlatformByName(req)
    for name in ("CUDA", "OpenCL", "CPU", "Reference"):
        try:
            return mm.Platform.getPlatformByName(name)
        except Exception:
            continue
    return mm.Platform.getPlatform(0)


def _calc_angle_rad(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.acos(cos_t))


def _calc_dihedral_rad(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    b0 = -(b - a)
    b1 = c - b
    b2 = d - c
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-12:
        return 0.0
    b1_u = b1 / n1
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return float(math.atan2(y, x))


def rocklin_charge_correction_kj_mol(
    net_charge_e: float,
    box_length_nm: float,
    *,
    temperature_K: float = 300.0,
    dielectric_solvent: float = 78.5,
    xi_ewald: float = -2.837297,
    solvent_gamma_nm2: float = 0.0,
    rip_kj_mol_nm3: float = 0.0,
) -> Dict[str, float]:
    """Analytical Rocklin et al. (2013) PME finite-size correction for charged perturbations."""
    q = float(net_charge_e)
    L = float(box_length_nm)
    if L <= 0.0 or not math.isfinite(L):
        raise ValueError(f"box_length_nm must be positive and finite, got {box_length_nm}")
    eps_s = float(dielectric_solvent)
    if eps_s <= 0.0:
        raise ValueError(f"dielectric_solvent must be > 0, got {dielectric_solvent}")

    if abs(q) < 1e-12:
        return {
            "delta_g_net_kj_mol": 0.0,
            "delta_g_usv_kj_mol": 0.0,
            "delta_g_dsc_kj_mol": 0.0,
            "delta_g_total_kj_mol": 0.0,
            "delta_g_total_kcal_mol": 0.0,
            "net_charge_e": 0.0,
            "box_length_nm": L,
            "temperature_K": float(temperature_K),
            "dielectric_solvent": eps_s,
        }

    # Rocklin et al. (2013) Eqs. (15)-(16):
    # Delta G_NET = - (k_e / 2) * (xi_EW / L) * q^2
    # Delta G_USV = + (k_e / 2) * (1 - 1/eps_s) * (xi_EW / L) * q^2
    # Net sum = - k_e * q^2 * xi_EW / (2 * eps_s * L) > 0 for xi_EW < 0
    pref = 0.5 * COULOMB_KJ_NM_MOL_E2 * (q * q) * float(xi_ewald) / L
    dg_net = -pref
    dg_usv = pref * (1.0 - 1.0 / eps_s)

    # Discrete-solvent / residual integrated potential (RIP) term:
    # - q * RIP / L^3  (and optional bulk water quadrupole trace gamma_s * rho_w)
    dg_rip = -q * float(rip_kj_mol_nm3) / (L**3)
    rho_water_nm3 = 33.32
    dg_quad = (
        -(2.0 * math.pi / 3.0) * COULOMB_KJ_NM_MOL_E2 * q * float(solvent_gamma_nm2) * rho_water_nm3
        if abs(float(solvent_gamma_nm2)) > 0.0
        else 0.0
    )
    dg_dsc = dg_rip + dg_quad
    dg_total = dg_net + dg_usv + dg_dsc

    return {
        "delta_g_net_kj_mol": float(dg_net),
        "delta_g_usv_kj_mol": float(dg_usv),
        "delta_g_dsc_kj_mol": float(dg_dsc),
        "delta_g_total_kj_mol": float(dg_total),
        "delta_g_total_kcal_mol": float(dg_total / KCAL_IN_KJ),
        "net_charge_e": q,
        "box_length_nm": L,
        "temperature_K": float(temperature_K),
        "dielectric_solvent": eps_s,
    }


def select_boresch_anchors(
    positions_nm: np.ndarray,
    protein_ca_indices: Sequence[int],
    ligand_heavy_indices: Sequence[int],
    *,
    min_sin_angle: float = 0.35,
) -> BoreschAnchors:
    """Select 3 non-collinear protein CA and 3 non-collinear ligand heavy-atom Boresch anchors."""
    pos = np.asarray(positions_nm, dtype=np.float64)
    p_idx = [int(i) for i in protein_ca_indices]
    l_idx = [int(i) for i in ligand_heavy_indices]
    if len(p_idx) < 3 or len(l_idx) < 3:
        raise ValueError(
            f"Need >= 3 protein CA atoms and >= 3 ligand heavy atoms, got {len(p_idx)} and {len(l_idx)}"
        )

    # Pick l0 closest to ligand centroid
    lig_com = np.mean(pos[l_idx], axis=0)
    l0 = min(l_idx, key=lambda idx: float(np.linalg.norm(pos[idx] - lig_com)))

    # Pick l1, l2 from ligand heavy atoms forming non-collinear triplet
    other_l = [i for i in l_idx if i != l0]
    best_lig: Optional[Tuple[float, int, int]] = None
    for i_idx, a in enumerate(other_l):
        if float(np.linalg.norm(pos[a] - pos[l0])) < 0.10:
            continue
        for b in other_l[i_idx + 1 :]:
            if float(np.linalg.norm(pos[b] - pos[a])) < 0.10:
                continue
            th_int = _calc_angle_rad(pos[l0], pos[a], pos[b])
            s_val = math.sin(th_int)
            if best_lig is None or s_val > best_lig[0]:
                best_lig = (s_val, a, b)
    if best_lig is None:
        l1, l2 = other_l[0], other_l[1]
    else:
        _, l1, l2 = best_lig

    # Search nearby protein CAs for well-conditioned (p0, p1, p2)
    near_p = sorted(p_idx, key=lambda idx: float(np.linalg.norm(pos[idx] - pos[l0])))[:12]
    best_pair: Optional[Tuple[float, Tuple[int, int, int]]] = None

    for p0 in near_p[:6]:
        r0 = float(np.linalg.norm(pos[l0] - pos[p0]))
        if r0 < 0.18:
            continue
        thB = _calc_angle_rad(pos[p0], pos[l0], pos[l1])
        sB = math.sin(thB)
        if sB < 0.15:
            continue
        for p1 in near_p:
            if p1 == p0 or float(np.linalg.norm(pos[p1] - pos[p0])) < 0.18:
                continue
            thA = _calc_angle_rad(pos[p1], pos[p0], pos[l0])
            sA = math.sin(thA)
            for p2 in near_p:
                if p2 in (p0, p1) or float(np.linalg.norm(pos[p2] - pos[p1])) < 0.18:
                    continue
                thP = _calc_angle_rad(pos[p2], pos[p1], pos[p0])
                sP = math.sin(thP)
                min_s = min(sA, sB, sP)
                if min_s >= min_sin_angle:
                    score = min_s - 0.1 * abs(r0 - 0.6)
                    if best_pair is None or score > best_pair[0]:
                        best_pair = (score, (p0, p1, p2))

    if best_pair is None:
        # Relax collinearity threshold to best available non-degenerate triplet
        for p0 in near_p:
            for p1 in near_p:
                if p1 == p0:
                    continue
                for p2 in near_p:
                    if p2 in (p0, p1):
                        continue
                    thA = _calc_angle_rad(pos[p1], pos[p0], pos[l0])
                    thB = _calc_angle_rad(pos[p0], pos[l0], pos[l1])
                    thP = _calc_angle_rad(pos[p2], pos[p1], pos[p0])
                    min_s = min(math.sin(thA), math.sin(thB), math.sin(thP))
                    if best_pair is None or min_s > best_pair[0]:
                        best_pair = (min_s, (p0, p1, p2))

    assert best_pair is not None
    p0, p1, p2 = best_pair[1]
    r0_nm = float(np.linalg.norm(pos[l0] - pos[p0]))
    thA = _calc_angle_rad(pos[p1], pos[p0], pos[l0])
    thB = _calc_angle_rad(pos[p0], pos[l0], pos[l1])
    phiA = _calc_dihedral_rad(pos[p2], pos[p1], pos[p0], pos[l0])
    phiB = _calc_dihedral_rad(pos[p1], pos[p0], pos[l0], pos[l1])
    phiC = _calc_dihedral_rad(pos[p0], pos[l0], pos[l1], pos[l2])

    return BoreschAnchors(
        protein_anchors=(p0, p1, p2),
        ligand_anchors=(l0, l1, l2),
        r0_nm=r0_nm,
        thetaA_rad=thA,
        thetaB_rad=thB,
        phiA_rad=phiA,
        phiB_rad=phiB,
        phiC_rad=phiC,
    )


def add_boresch_restraints(
    system: Any,
    anchors: BoreschAnchors,
    *,
    k_r: float = 4184.0,
    k_theta: float = 418.4,
    k_phi: float = 418.4,
    lambda_restraint: float = 1.0,
    temperature_K: float = 300.0,
) -> Dict[str, Any]:
    """Attach a 6-DOF Boresch `CustomCompoundBondForce` scaled by `lambda_restraint` to `system`."""
    import openmm as mm

    two_pi = 2.0 * math.pi
    pi = math.pi
    expr = (
        "lambda_restraint * ("
        "0.5 * k_r * (distance(p3, p4) - r0)^2 + "
        "0.5 * k_theta * ((angle(p2, p3, p4) - thA)^2 + (angle(p3, p4, p5) - thB)^2) + "
        "0.5 * k_phi * (dphiA^2 + dphiB^2 + dphiC^2)"
        "); "
        f"dphiA = dihedral(p1, p2, p3, p4) - phiA - {two_pi:.15f} * floor((dihedral(p1, p2, p3, p4) - phiA + {pi:.15f}) / {two_pi:.15f}); "
        f"dphiB = dihedral(p2, p3, p4, p5) - phiB - {two_pi:.15f} * floor((dihedral(p2, p3, p4, p5) - phiB + {pi:.15f}) / {two_pi:.15f}); "
        f"dphiC = dihedral(p3, p4, p5, p6) - phiC - {two_pi:.15f} * floor((dihedral(p3, p4, p5, p6) - phiC + {pi:.15f}) / {two_pi:.15f})"
    )
    force = mm.CustomCompoundBondForce(6, expr)
    force.addGlobalParameter("lambda_restraint", float(lambda_restraint))
    for pname in ("r0", "thA", "thB", "phiA", "phiB", "phiC", "k_r", "k_theta", "k_phi"):
        force.addPerBondParameter(pname)

    p0, p1, p2 = anchors.protein_anchors
    l0, l1, l2 = anchors.ligand_anchors
    force.addBond(
        [p2, p1, p0, l0, l1, l2],
        [
            float(anchors.r0_nm),
            float(anchors.thetaA_rad),
            float(anchors.thetaB_rad),
            float(anchors.phiA_rad),
            float(anchors.phiB_rad),
            float(anchors.phiC_rad),
            float(k_r),
            float(k_theta),
            float(k_phi),
        ],
    )
    if system.usesPeriodicBoundaryConditions():
        force.setUsesPeriodicBoundaryConditions(True)
    force_idx = system.addForce(force)

    dg_restrain = boresch_restraint_free_energy_kj_mol(
        anchors.r0_nm,
        anchors.thetaA_rad,
        anchors.thetaB_rad,
        float(k_r),
        float(k_theta),
        float(k_theta),
        float(k_phi),
        float(k_phi),
        float(k_phi),
        temperature_K=float(temperature_K),
    )
    return {
        "force": force,
        "force_index": int(force_idx),
        "delta_g_restrain_kj_mol": float(dg_restrain),
        "delta_g_release_kj_mol": float(-dg_restrain),
        "anchors": anchors,
    }


def _copy_all_exclusions(nb: Any, cnb: Any) -> None:
    for ex_idx in range(nb.getNumExceptions()):
        p1, p2, _, _, _ = nb.getExceptionParameters(ex_idx)
        cnb.addExclusion(p1, p2)


def build_alchemical_abfe_system(
    system: Any,
    ligand_indices: Sequence[int],
    *,
    softcore_alpha: float = 0.5,
    cutoff_nm: float = 0.85,
    anchors: Optional[BoreschAnchors] = None,
    k_r: float = 4184.0,
    k_theta: float = 418.4,
    k_phi: float = 418.4,
    temperature_K: float = 300.0,
) -> Tuple[Any, Dict[str, Any]]:
    """Build an OpenMM PME alchemical decoupling System with `lambda_elec`, `lambda_sterics`, and optional Boresch restraint."""
    import openmm as mm
    from openmm import unit

    alc_sys = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    nb = next(f for f in alc_sys.getForces() if isinstance(f, mm.NonbondedForce))
    nb.addGlobalParameter("lambda_elec", 1.0)
    nb.addGlobalParameter("lambda_sterics", 1.0)

    n_particles = alc_sys.getNumParticles()
    lig_set = {int(i) for i in ligand_indices}
    env_set = set(range(n_particles)) - lig_set
    is_periodic = nb.getNonbondedMethod() in (
        mm.NonbondedForce.PME,
        mm.NonbondedForce.Ewald,
        mm.NonbondedForce.CutoffPeriodic,
    )
    eff_cutoff = min(float(cutoff_nm), nb.getCutoffDistance().value_in_unit(unit.nanometer))

    sigmas: List[float] = []
    epsilons: List[float] = []
    for i in range(n_particles):
        q, sig, eps = nb.getParticleParameters(i)
        q_val = q.value_in_unit(unit.elementary_charge)
        sig_val = sig.value_in_unit(unit.nanometer)
        eps_val = eps.value_in_unit(unit.kilojoule_per_mole)
        sigmas.append(sig_val)
        epsilons.append(eps_val)
        if i in lig_set:
            nb.setParticleParameters(i, 0.0, sig_val, 0.0)
            if abs(q_val) > 0.0:
                nb.addParticleParameterOffset("lambda_elec", i, q_val, 0.0, 0.0)

    # Scale intra-ligand 1-4 electrostatic exceptions by lambda_elec while keeping 1-4 LJ intact
    for ex_idx in range(nb.getNumExceptions()):
        p1, p2, qp, sig_ex, eps_ex = nb.getExceptionParameters(ex_idx)
        if p1 in lig_set and p2 in lig_set:
            qp_val = qp.value_in_unit(unit.elementary_charge**2)
            if abs(qp_val) > 0.0:
                nb.setExceptionParameters(
                    ex_idx,
                    p1,
                    p2,
                    0.0,
                    sig_ex.value_in_unit(unit.nanometer),
                    eps_ex.value_in_unit(unit.kilojoule_per_mole),
                )
                nb.addExceptionParameterOffset("lambda_elec", ex_idx, qp_val, 0.0, 0.0)

    # Beutler soft-core LJ for ligand-environment interactions
    if env_set and lig_set:
        sc_expr = (
            "4.0 * lambda_sterics * eps * (s * s - s); "
            "s = sig6 / (alpha_sc * (1.0 - lambda_sterics)^2 * sig6 + r^6); "
            "sig6 = (0.5 * (sig1 + sig2))^6; "
            "eps = sqrt(eps1 * eps2)"
        )
        cnb_env = mm.CustomNonbondedForce(sc_expr)
        cnb_env.addGlobalParameter("lambda_sterics", 1.0)
        cnb_env.addGlobalParameter("alpha_sc", float(softcore_alpha))
        cnb_env.addPerParticleParameter("sig")
        cnb_env.addPerParticleParameter("eps")
        for i in range(n_particles):
            cnb_env.addParticle([sigmas[i], epsilons[i]])
        cnb_env.setNonbondedMethod(
            mm.CustomNonbondedForce.CutoffPeriodic if is_periodic else mm.CustomNonbondedForce.NoCutoff
        )
        cnb_env.setCutoffDistance(eff_cutoff)
        cnb_env.setUseLongRangeCorrection(bool(is_periodic))
        _copy_all_exclusions(nb, cnb_env)
        cnb_env.addInteractionGroup(lig_set, env_set)
        alc_sys.addForce(cnb_env)

    # Intra-ligand >= 1-5 LJ (always coupled at full strength for decoupling cycle)
    if len(lig_set) >= 2:
        lj_expr = "4.0 * eps * (s6^2 - s6); s6 = (0.5 * (sig1 + sig2) / r)^6; eps = sqrt(eps1 * eps2)"
        cnb_intra = mm.CustomNonbondedForce(lj_expr)
        cnb_intra.addPerParticleParameter("sig")
        cnb_intra.addPerParticleParameter("eps")
        for i in range(n_particles):
            cnb_intra.addParticle([sigmas[i], epsilons[i]])
        cnb_intra.setNonbondedMethod(
            mm.CustomNonbondedForce.CutoffPeriodic if is_periodic else mm.CustomNonbondedForce.NoCutoff
        )
        cnb_intra.setCutoffDistance(eff_cutoff)
        cnb_intra.setUseLongRangeCorrection(False)
        _copy_all_exclusions(nb, cnb_intra)
        cnb_intra.addInteractionGroup(lig_set, lig_set)
        alc_sys.addForce(cnb_intra)

    restraint_info: Optional[Dict[str, Any]] = None
    if anchors is not None:
        restraint_info = add_boresch_restraints(
            alc_sys,
            anchors,
            k_r=k_r,
            k_theta=k_theta,
            k_phi=k_phi,
            lambda_restraint=1.0,
            temperature_K=temperature_K,
        )

    info = {
        "ligand_indices": sorted(lig_set),
        "environment_indices": sorted(env_set),
        "is_periodic": is_periodic,
        "cutoff_nm": eff_cutoff,
        "softcore_alpha": float(softcore_alpha),
        "restraint_info": restraint_info,
    }
    return alc_sys, info


def _kabsch_align(mobile: np.ndarray, target: np.ndarray, core_pairs: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Rigid-body align `mobile` coordinates onto `target` using mapped `core_pairs`."""
    if len(core_pairs) == 0:
        return mobile - np.mean(mobile, axis=0, keepdims=True) + np.mean(target, axis=0, keepdims=True)

    idx_t = [a for a, _ in core_pairs]
    idx_m = [b for _, b in core_pairs]
    P = mobile[idx_m]
    Q = target[idx_t]
    c_P = np.mean(P, axis=0, keepdims=True)
    c_Q = np.mean(Q, axis=0, keepdims=True)
    if len(core_pairs) < 3:
        return mobile - c_P + c_Q

    P0 = P - c_P
    Q0 = Q - c_Q
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (mobile - c_P) @ R.T + c_Q


def _extract_nonbonded_params(sys: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[Tuple[int, int], Tuple[float, float, float]]]:
    import openmm as mm
    from openmm import unit

    nb = next(f for f in sys.getForces() if isinstance(f, mm.NonbondedForce))
    n = sys.getNumParticles()
    q = np.zeros(n, dtype=np.float64)
    sig = np.zeros(n, dtype=np.float64)
    eps = np.zeros(n, dtype=np.float64)
    for i in range(n):
        qi, si, ei = nb.getParticleParameters(i)
        q[i] = qi.value_in_unit(unit.elementary_charge)
        sig[i] = si.value_in_unit(unit.nanometer)
        eps[i] = ei.value_in_unit(unit.kilojoule_per_mole)
    exc: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
    for ex in range(nb.getNumExceptions()):
        p1, p2, qp, s_ex, e_ex = nb.getExceptionParameters(ex)
        key = (min(p1, p2), max(p1, p2))
        exc[key] = (
            qp.value_in_unit(unit.elementary_charge**2),
            s_ex.value_in_unit(unit.nanometer),
            e_ex.value_in_unit(unit.kilojoule_per_mole),
        )
    return q, sig, eps, exc


def _build_hybrid_solvation_topology(lig_a: Any, lig_b: Any, mapping: Any, n_hyb: int, map_a: Dict[int, int], map_b: Dict[int, int]) -> Tuple[Any, str]:
    """Create an OpenMM Topology + XML template for the hybrid ligand for TIP3P box solvation."""
    from openmm import app, unit

    top = app.Topology()
    chain = top.addChain("H")
    res = top.addResidue("HYB", chain)

    atoms_a = list(lig_a.topology.atoms())
    atoms_b = list(lig_b.topology.atoms())
    hyb_to_elem: Dict[int, Any] = {}
    for ia, h in map_a.items():
        hyb_to_elem[h] = atoms_a[ia].element
    for ib, h in map_b.items():
        if h not in hyb_to_elem:
            hyb_to_elem[h] = atoms_b[ib].element

    hyb_atoms = [top.addAtom(f"H{idx + 1}", hyb_to_elem[idx], res) for idx in range(n_hyb)]
    added_bonds = set()
    for bond in lig_a.topology.bonds():
        h1, h2 = map_a[bond.atom1.index], map_a[bond.atom2.index]
        pair = (min(h1, h2), max(h1, h2))
        if pair not in added_bonds:
            top.addBond(hyb_atoms[pair[0]], hyb_atoms[pair[1]])
            added_bonds.add(pair)
    for bond in lig_b.topology.bonds():
        h1, h2 = map_b[bond.atom1.index], map_b[bond.atom2.index]
        pair = (min(h1, h2), max(h1, h2))
        if pair not in added_bonds:
            top.addBond(hyb_atoms[pair[0]], hyb_atoms[pair[1]])
            added_bonds.add(pair)

    q_a, sig_a, eps_a, _ = _extract_nonbonded_params(lig_a.system)
    q_b, sig_b, eps_b, _ = _extract_nonbonded_params(lig_b.system)
    lines = ["<ForceField>", "  <AtomTypes>"]
    for h in range(n_hyb):
        elem = hyb_to_elem[h].symbol if hyb_to_elem[h] is not None else "C"
        lines.append(f'    <Type name="HYB_{h}" class="HYB_{h}" element="{elem}" mass="12.0"/>')
    lines += ["  </AtomTypes>", "  <Residues>", '    <Residue name="HYB">']
    for h in range(n_hyb):
        lines.append(f'      <Atom name="H{h + 1}" type="HYB_{h}"/>')
    for p1, p2 in sorted(added_bonds):
        lines.append(f'      <Bond atomName1="H{p1 + 1}" atomName2="H{p2 + 1}"/>')
    lines += ["    </Residue>", "  </Residues>", '  <NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">']
    inv_a = {v: k for k, v in map_a.items()}
    inv_b = {v: k for k, v in map_b.items()}
    for h in range(n_hyb):
        if h in inv_a:
            ia = inv_a[h]
            q_val, s_val, e_val = q_a[ia], sig_a[ia], eps_a[ia]
        else:
            ib = inv_b[h]
            q_val, s_val, e_val = 0.0, sig_b[ib], eps_b[ib]
        lines.append(
            f'    <Atom type="HYB_{h}" charge="{q_val:.8f}" sigma="{max(s_val, 0.1):.8f}" epsilon="{e_val:.8f}"/>'
        )
    lines += ["  </NonbondedForce>", "</ForceField>"]
    return top, "\n".join(lines)


def build_hybrid_rbfe_system(
    lig_a: Any,
    lig_b: Any,
    mapping: Any,
    *,
    env_system: Optional[Any] = None,
    env_positions_nm: Optional[np.ndarray] = None,
    solvent_box_nm: Optional[Tuple[float, float, float]] = None,
    cutoff_nm: float = 0.85,
    softcore_alpha: float = 0.5,
    padding_nm: float = 0.9,
) -> Tuple[Any, Dict[str, Any]]:
    """Build an OpenMM PME hybrid/dual-topology RBFE System interpolating A (`lambda=0`) <-> B (`lambda=1`)."""
    import io
    import openmm as mm
    from openmm import app, unit

    n_a = lig_a.system.getNumParticles()
    n_b = lig_b.system.getNumParticles()
    core_pairs = list(mapping.core_pairs)
    core_a = [ia for ia, _ in core_pairs]
    core_b = [ib for _, ib in core_pairs]
    core_a_set = set(core_a)
    core_b_set = set(core_b)
    unique_a_orig = [i for i in range(n_a) if i not in core_a_set]
    unique_b_orig = [j for j in range(n_b) if j not in core_b_set]

    n_core = len(core_pairs)
    n_ua = len(unique_a_orig)
    n_ub = len(unique_b_orig)
    n_hyb = n_core + n_ua + n_ub

    map_a: Dict[int, int] = {}
    map_b: Dict[int, int] = {}
    for k, (ia, ib) in enumerate(core_pairs):
        map_a[ia] = k
        map_b[ib] = k
    for offset, ia in enumerate(unique_a_orig):
        map_a[ia] = n_core + offset
    for offset, ib in enumerate(unique_b_orig):
        map_b[ib] = n_core + n_ua + offset

    core_set = set(range(n_core))
    ua_set = set(range(n_core, n_core + n_ua))
    ub_set = set(range(n_core + n_ua, n_hyb))

    aligned_pos_b = _kabsch_align(lig_b.positions_nm, lig_a.positions_nm, core_pairs)
    hyb_pos = np.zeros((n_hyb, 3), dtype=np.float64)
    for k, (ia, _) in enumerate(core_pairs):
        hyb_pos[k] = lig_a.positions_nm[ia]
    for ia in unique_a_orig:
        hyb_pos[map_a[ia]] = lig_a.positions_nm[ia]
    for ib in unique_b_orig:
        hyb_pos[map_b[ib]] = aligned_pos_b[ib]

    if env_system is None:
        hyb_top, hyb_xml = _build_hybrid_solvation_topology(lig_a, lig_b, mapping, n_hyb, map_a, map_b)
        modeller = app.Modeller(hyb_top, hyb_pos * unit.nanometer)
        solv_ff = app.ForceField("amber14/tip3p.xml")
        solv_ff.loadFile(io.StringIO(hyb_xml))
        if solvent_box_nm is not None:
            bx, by, bz = [float(v) for v in solvent_box_nm]
            modeller.addSolvent(
                solv_ff,
                model="tip3p",
                boxSize=mm.Vec3(bx, by, bz) * unit.nanometer,
                neutralize=False,
            )
        else:
            modeller.addSolvent(
                solv_ff,
                model="tip3p",
                padding=float(padding_nm) * unit.nanometer,
                neutralize=False,
            )
        vecs = modeller.topology.getPeriodicBoxVectors()
        box_nm = np.asarray(vecs.value_in_unit(unit.nanometer), dtype=np.float64)
        face_areas = np.linalg.norm(np.cross(box_nm, np.roll(box_nm, 1, axis=0)), axis=1)
        half_height = 0.5 * abs(float(np.linalg.det(box_nm))) / max(float(np.max(face_areas)), 1e-12)
        eff_cutoff = min(float(cutoff_nm), 0.9 * half_height)

        # Strip HYB residue to construct pure TIP3P environment System
        solv_mod = app.Modeller(modeller.topology, modeller.positions)
        hyb_res = next(iter(solv_mod.topology.residues()))
        solv_mod.delete([hyb_res])
        tip3p_ff = app.ForceField("amber14/tip3p.xml")
        env_sys_local = tip3p_ff.createSystem(
            solv_mod.topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=eff_cutoff * unit.nanometer,
            constraints=app.HBonds,
            rigidWater=True,
            removeCMMotion=False,
        )
        all_pos_nm = np.asarray(modeller.positions.value_in_unit(unit.nanometer), dtype=np.float64)
        env_pos_local = all_pos_nm[n_hyb:]
        box_vecs = env_sys_local.getDefaultPeriodicBoxVectors()
    else:
        if env_positions_nm is None:
            raise ValueError("env_positions_nm must be provided when env_system is supplied")
        env_sys_local = env_system
        env_pos_local = np.asarray(env_positions_nm, dtype=np.float64)
        box_vecs = env_sys_local.getDefaultPeriodicBoxVectors()
        env_nb = next(f for f in env_sys_local.getForces() if isinstance(f, mm.NonbondedForce))
        eff_cutoff = min(float(cutoff_nm), env_nb.getCutoffDistance().value_in_unit(unit.nanometer))

    n_env = env_sys_local.getNumParticles()
    n_total = n_hyb + n_env
    env_set = set(range(n_hyb, n_total))
    full_pos_nm = np.vstack([hyb_pos, env_pos_local]) if n_env > 0 else hyb_pos

    hyb_sys = mm.System()
    hyb_sys.setDefaultPeriodicBoxVectors(*box_vecs)

    # Particle masses
    inv_a = {v: k for k, v in map_a.items()}
    inv_b = {v: k for k, v in map_b.items()}
    for h in range(n_hyb):
        if h in core_set:
            m_a = lig_a.system.getParticleMass(inv_a[h]).value_in_unit(unit.dalton)
            m_b = lig_b.system.getParticleMass(inv_b[h]).value_in_unit(unit.dalton)
            hyb_sys.addParticle(0.5 * (m_a + m_b))
        elif h in ua_set:
            hyb_sys.addParticle(lig_a.system.getParticleMass(inv_a[h]))
        else:
            hyb_sys.addParticle(lig_b.system.getParticleMass(inv_b[h]))
    for i in range(n_env):
        hyb_sys.addParticle(env_sys_local.getParticleMass(i))

    # Constraints
    core_constraints_a: Dict[Tuple[int, int], float] = {}
    core_constraints_b: Dict[Tuple[int, int], float] = {}
    for c in range(lig_a.system.getNumConstraints()):
        p1, p2, d = lig_a.system.getConstraintParameters(c)
        h1, h2 = map_a[p1], map_a[p2]
        if h1 in core_set and h2 in core_set:
            core_constraints_a[(min(h1, h2), max(h1, h2))] = d.value_in_unit(unit.nanometer)
        else:
            hyb_sys.addConstraint(h1, h2, d)
    for c in range(lig_b.system.getNumConstraints()):
        p1, p2, d = lig_b.system.getConstraintParameters(c)
        h1, h2 = map_b[p1], map_b[p2]
        if h1 in core_set and h2 in core_set:
            core_constraints_b[(min(h1, h2), max(h1, h2))] = d.value_in_unit(unit.nanometer)
        else:
            hyb_sys.addConstraint(h1, h2, d)
    for pair in set(core_constraints_a) | set(core_constraints_b):
        da = core_constraints_a.get(pair)
        db = core_constraints_b.get(pair)
        if da is not None and db is not None and abs(da - db) < 1e-6:
            hyb_sys.addConstraint(pair[0], pair[1], da)
        else:
            d_val = da if da is not None else db
            hyb_sys.addConstraint(pair[0], pair[1], d_val)
    for c in range(env_sys_local.getNumConstraints()):
        p1, p2, d = env_sys_local.getConstraintParameters(c)
        hyb_sys.addConstraint(n_hyb + p1, n_hyb + p2, d)

    # Bonded terms: fixed for unique-touching terms & env; lambda-interpolated for core-only terms
    fixed_bonds = mm.HarmonicBondForce()
    fixed_angles = mm.HarmonicAngleForce()
    fixed_torsions = mm.PeriodicTorsionForce()

    core_bonds = mm.CustomBondForce("((1.0 - lambda_sterics) * w_a + lambda_sterics * w_b) * 0.5 * k * (r - r0)^2")
    core_bonds.addGlobalParameter("lambda_sterics", 0.0)
    core_bonds.addPerBondParameter("w_a")
    core_bonds.addPerBondParameter("w_b")
    core_bonds.addPerBondParameter("r0")
    core_bonds.addPerBondParameter("k")

    core_angles = mm.CustomAngleForce("((1.0 - lambda_sterics) * w_a + lambda_sterics * w_b) * 0.5 * k * (theta - theta0)^2")
    core_angles.addGlobalParameter("lambda_sterics", 0.0)
    core_angles.addPerAngleParameter("w_a")
    core_angles.addPerAngleParameter("w_b")
    core_angles.addPerAngleParameter("theta0")
    core_angles.addPerAngleParameter("k")

    core_torsions = mm.CustomTorsionForce("((1.0 - lambda_sterics) * w_a + lambda_sterics * w_b) * k * (1.0 + cos(n * theta - phase))")
    core_torsions.addGlobalParameter("lambda_sterics", 0.0)
    core_torsions.addPerTorsionParameter("w_a")
    core_torsions.addPerTorsionParameter("w_b")
    core_torsions.addPerTorsionParameter("n")
    core_torsions.addPerTorsionParameter("phase")
    core_torsions.addPerTorsionParameter("k")

    def _add_ligand_bonded(src_sys: Any, mapper: Dict[int, int], wa: float, wb: float) -> None:
        for force in src_sys.getForces():
            if isinstance(force, mm.HarmonicBondForce):
                for idx in range(force.getNumBonds()):
                    p1, p2, r0, k = force.getBondParameters(idx)
                    h1, h2 = mapper[p1], mapper[p2]
                    if h1 in core_set and h2 in core_set:
                        core_bonds.addBond(h1, h2, [wa, wb, r0.value_in_unit(unit.nanometer), k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2)])
                    else:
                        fixed_bonds.addBond(h1, h2, r0, k)
            elif isinstance(force, mm.HarmonicAngleForce):
                for idx in range(force.getNumAngles()):
                    p1, p2, p3, th0, k = force.getAngleParameters(idx)
                    h1, h2, h3 = mapper[p1], mapper[p2], mapper[p3]
                    if h1 in core_set and h2 in core_set and h3 in core_set:
                        core_angles.addAngle(h1, h2, h3, [wa, wb, th0.value_in_unit(unit.radian), k.value_in_unit(unit.kilojoule_per_mole / unit.radian**2)])
                    else:
                        fixed_angles.addAngle(h1, h2, h3, th0, k)
            elif isinstance(force, mm.PeriodicTorsionForce):
                for idx in range(force.getNumTorsions()):
                    p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(idx)
                    h1, h2, h3, h4 = mapper[p1], mapper[p2], mapper[p3], mapper[p4]
                    if h1 in core_set and h2 in core_set and h3 in core_set and h4 in core_set:
                        core_torsions.addTorsion(h1, h2, h3, h4, [wa, wb, float(per), phase.value_in_unit(unit.radian), k.value_in_unit(unit.kilojoule_per_mole)])
                    else:
                        fixed_torsions.addTorsion(h1, h2, h3, h4, per, phase, k)

    _add_ligand_bonded(lig_a.system, map_a, 1.0, 0.0)
    _add_ligand_bonded(lig_b.system, map_b, 0.0, 1.0)

    # Copy environment bonded forces
    for force in env_sys_local.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for idx in range(force.getNumBonds()):
                p1, p2, r0, k = force.getBondParameters(idx)
                fixed_bonds.addBond(n_hyb + p1, n_hyb + p2, r0, k)
        elif isinstance(force, mm.HarmonicAngleForce):
            for idx in range(force.getNumAngles()):
                p1, p2, p3, th0, k = force.getAngleParameters(idx)
                fixed_angles.addAngle(n_hyb + p1, n_hyb + p2, n_hyb + p3, th0, k)
        elif isinstance(force, mm.PeriodicTorsionForce):
            for idx in range(force.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(idx)
                fixed_torsions.addTorsion(n_hyb + p1, n_hyb + p2, n_hyb + p3, n_hyb + p4, per, phase, k)

    for f in (fixed_bonds, fixed_angles, fixed_torsions, core_bonds, core_angles, core_torsions):
        hyb_sys.addForce(f)

    # NonbondedForce (PME electrostatics + env-env LJ)
    q_a, sig_a, eps_a, exc_a = _extract_nonbonded_params(lig_a.system)
    q_b, sig_b, eps_b, exc_b = _extract_nonbonded_params(lig_b.system)
    if n_env > 0:
        q_e, sig_e, eps_e, exc_e = _extract_nonbonded_params(env_sys_local)
        env_nb = next(f for f in env_sys_local.getForces() if isinstance(f, mm.NonbondedForce))
        nb_method = env_nb.getNonbondedMethod()
    else:
        q_e, sig_e, eps_e, exc_e = np.zeros(0), np.zeros(0), np.zeros(0), {}
        nb_method = mm.NonbondedForce.NoCutoff

    is_periodic = nb_method in (
        mm.NonbondedForce.PME,
        mm.NonbondedForce.Ewald,
        mm.NonbondedForce.CutoffPeriodic,
    )
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(nb_method)
    nb.setCutoffDistance(eff_cutoff)
    nb.setUseDispersionCorrection(bool(is_periodic))
    nb.addGlobalParameter("lambda_elec", 0.0)
    nb.addGlobalParameter("lambda_sterics", 0.0)

    sig_a_hyb = np.zeros(n_total, dtype=np.float64)
    eps_a_hyb = np.zeros(n_total, dtype=np.float64)
    sig_b_hyb = np.zeros(n_total, dtype=np.float64)
    eps_b_hyb = np.zeros(n_total, dtype=np.float64)

    for h in range(n_hyb):
        if h in core_set:
            ia, ib = inv_a[h], inv_b[h]
            qa0, qb0 = float(q_a[ia]), float(q_b[ib])
            nb.addParticle(qa0, 0.3, 0.0)
            if abs(qb0 - qa0) > 0.0:
                nb.addParticleParameterOffset("lambda_elec", h, qb0 - qa0, 0.0, 0.0)
            sig_a_hyb[h], eps_a_hyb[h] = sig_a[ia], eps_a[ia]
            sig_b_hyb[h], eps_b_hyb[h] = sig_b[ib], eps_b[ib]
        elif h in ua_set:
            ia = inv_a[h]
            qa0 = float(q_a[ia])
            nb.addParticle(qa0, 0.3, 0.0)
            if abs(qa0) > 0.0:
                nb.addParticleParameterOffset("lambda_elec", h, -qa0, 0.0, 0.0)
            sig_a_hyb[h], eps_a_hyb[h] = sig_a[ia], eps_a[ia]
            sig_b_hyb[h], eps_b_hyb[h] = sig_a[ia], 0.0
        else:
            ib = inv_b[h]
            qb0 = float(q_b[ib])
            nb.addParticle(0.0, 0.3, 0.0)
            if abs(qb0) > 0.0:
                nb.addParticleParameterOffset("lambda_elec", h, qb0, 0.0, 0.0)
            sig_a_hyb[h], eps_a_hyb[h] = sig_b[ib], 0.0
            sig_b_hyb[h], eps_b_hyb[h] = sig_b[ib], eps_b[ib]

    for i in range(n_env):
        nb.addParticle(float(q_e[i]), float(sig_e[i]), float(eps_e[i]))
        sig_a_hyb[n_hyb + i] = sig_e[i]
        eps_a_hyb[n_hyb + i] = eps_e[i]
        sig_b_hyb[n_hyb + i] = sig_e[i]
        eps_b_hyb[n_hyb + i] = eps_e[i]

    # Merge exceptions from A, B, env, and exclude all (unique_a, unique_b) cross pairs
    merged_exc_a: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
    merged_exc_b: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
    for (p1, p2), vals in exc_a.items():
        h1, h2 = map_a[p1], map_a[p2]
        merged_exc_a[(min(h1, h2), max(h1, h2))] = vals
    for (p1, p2), vals in exc_b.items():
        h1, h2 = map_b[p1], map_b[p2]
        merged_exc_b[(min(h1, h2), max(h1, h2))] = vals

    lj14_bonds = mm.CustomBondForce(
        "((1.0 - lambda_sterics) * eps_a * (4.0 * ((sig_a/r)^12 - (sig_a/r)^6)) + "
        "lambda_sterics * eps_b * (4.0 * ((sig_b/r)^12 - (sig_b/r)^6)))"
    )
    lj14_bonds.addGlobalParameter("lambda_sterics", 0.0)
    for p in ("sig_a", "eps_a", "sig_b", "eps_b"):
        lj14_bonds.addPerBondParameter(p)

    all_hyb_exc_pairs = set(merged_exc_a) | set(merged_exc_b)
    for ua in ua_set:
        for ub in ub_set:
            all_hyb_exc_pairs.add((min(ua, ub), max(ua, ub)))

    for p1, p2 in sorted(all_hyb_exc_pairs):
        qpa, sa, ea = merged_exc_a.get((p1, p2), (0.0, 0.3, 0.0))
        qpb, sb, eb = merged_exc_b.get((p1, p2), (0.0, 0.3, 0.0))
        ex_idx = nb.addException(p1, p2, qpa, 0.3, 0.0)
        if abs(qpb - qpa) > 0.0:
            nb.addExceptionParameterOffset("lambda_elec", ex_idx, qpb - qpa, 0.0, 0.0)
        if ea > 0.0 or eb > 0.0:
            lj14_bonds.addBond(p1, p2, [sa, ea, sb, eb])

    for (p1, p2), (qp, s_ex, e_ex) in exc_e.items():
        nb.addException(n_hyb + p1, n_hyb + p2, qp, s_ex, e_ex)

    hyb_sys.addForce(nb)
    if lj14_bonds.getNumBonds() > 0:
        hyb_sys.addForce(lj14_bonds)

    cnb_method = mm.CustomNonbondedForce.CutoffPeriodic if is_periodic else mm.CustomNonbondedForce.NoCutoff

    def _make_cnb(expr: str, per_params: Sequence[str], param_rows: Sequence[Sequence[float]], long_range: bool) -> Any:
        cnb = mm.CustomNonbondedForce(expr)
        for p in per_params:
            cnb.addPerParticleParameter(p)
        for row in param_rows:
            cnb.addParticle(list(row))
        cnb.setNonbondedMethod(cnb_method)
        cnb.setCutoffDistance(eff_cutoff)
        cnb.setUseLongRangeCorrection(bool(is_periodic and long_range))
        _copy_all_exclusions(nb, cnb)
        return cnb

    rows_a = [[float(sig_a_hyb[i]), float(eps_a_hyb[i])] for i in range(n_total)]
    rows_b = [[float(sig_b_hyb[i]), float(eps_b_hyb[i])] for i in range(n_total)]
    rows_core = [
        [float(sig_a_hyb[i]), float(eps_a_hyb[i]), float(sig_b_hyb[i]), float(eps_b_hyb[i])]
        for i in range(n_total)
    ]

    # 1) Unique-A soft-core LJ (decouples as lambda_sterics: 0 -> 1)
    if ua_set and (env_set or core_set):
        expr_ua = (
            "4.0 * (1.0 - lambda_sterics) * eps * (s * s - s); "
            "s = sig6 / (alpha_sc * lambda_sterics^2 * sig6 + r^6); "
            "sig6 = (0.5 * (sig1 + sig2))^6; eps = sqrt(eps1 * eps2)"
        )
        cnb_ua = _make_cnb(expr_ua, ("sig", "eps"), rows_a, long_range=True)
        cnb_ua.addGlobalParameter("lambda_sterics", 0.0)
        cnb_ua.addGlobalParameter("alpha_sc", float(softcore_alpha))
        if env_set:
            cnb_ua.addInteractionGroup(ua_set, env_set)
        if core_set:
            cnb_ua.addInteractionGroup(ua_set, core_set)
        hyb_sys.addForce(cnb_ua)

    # 2) Unique-B soft-core LJ (couples as lambda_sterics: 0 -> 1)
    if ub_set and (env_set or core_set):
        expr_ub = (
            "4.0 * lambda_sterics * eps * (s * s - s); "
            "s = sig6 / (alpha_sc * (1.0 - lambda_sterics)^2 * sig6 + r^6); "
            "sig6 = (0.5 * (sig1 + sig2))^6; eps = sqrt(eps1 * eps2)"
        )
        cnb_ub = _make_cnb(expr_ub, ("sig", "eps"), rows_b, long_range=True)
        cnb_ub.addGlobalParameter("lambda_sterics", 0.0)
        cnb_ub.addGlobalParameter("alpha_sc", float(softcore_alpha))
        if env_set:
            cnb_ub.addInteractionGroup(ub_set, env_set)
        if core_set:
            cnb_ub.addInteractionGroup(ub_set, core_set)
        hyb_sys.addForce(cnb_ub)

    # 3) Core vs Environment & Core vs Core interpolated 12-6 LJ
    if core_set and (env_set or len(core_set) >= 2):
        expr_core = (
            "4.0 * eps * (s6^2 - s6); s6 = (0.5 * (s_i + s_j) / r)^6; eps = sqrt(e_i * e_j); "
            "s_i = (1.0 - lambda_sterics) * siga1 + lambda_sterics * sigb1; "
            "s_j = (1.0 - lambda_sterics) * siga2 + lambda_sterics * sigb2; "
            "e_i = (1.0 - lambda_sterics) * epsa1 + lambda_sterics * epsb1; "
            "e_j = (1.0 - lambda_sterics) * epsa2 + lambda_sterics * epsb2"
        )
        cnb_core = _make_cnb(expr_core, ("siga", "epsa", "sigb", "epsb"), rows_core, long_range=True)
        cnb_core.addGlobalParameter("lambda_sterics", 0.0)
        if env_set:
            cnb_core.addInteractionGroup(core_set, env_set)
        if len(core_set) >= 2:
            cnb_core.addInteractionGroup(core_set, core_set)
        hyb_sys.addForce(cnb_core)

    # 4) Intra-unique internal >= 1-5 LJ (kept intact so dummy internal conformational sampling cancels)
    if len(ua_set) >= 2:
        expr_lj = "4.0 * eps * (s6^2 - s6); s6 = (0.5 * (sig1 + sig2) / r)^6; eps = sqrt(eps1 * eps2)"
        cnb_uaa = _make_cnb(expr_lj, ("sig", "eps"), rows_a, long_range=False)
        cnb_uaa.addInteractionGroup(ua_set, ua_set)
        hyb_sys.addForce(cnb_uaa)
    if len(ub_set) >= 2:
        expr_lj = "4.0 * eps * (s6^2 - s6); s6 = (0.5 * (sig1 + sig2) / r)^6; eps = sqrt(eps1 * eps2)"
        cnb_ubb = _make_cnb(expr_lj, ("sig", "eps"), rows_b, long_range=False)
        cnb_ubb.addInteractionGroup(ub_set, ub_set)
        hyb_sys.addForce(cnb_ubb)

    hyb_sys.addForce(mm.CMMotionRemover())

    info = {
        "positions_nm": full_pos_nm,
        "core_indices": sorted(core_set),
        "unique_a_indices": sorted(ua_set),
        "unique_b_indices": sorted(ub_set),
        "environment_indices": sorted(env_set),
        "map_a": map_a,
        "map_b": map_b,
        "cutoff_nm": eff_cutoff,
        "is_periodic": is_periodic,
        "n_hybrid_atoms": n_hyb,
        "n_total_atoms": n_total,
    }
    return hyb_sys, info


def _normalize_lambda_schedule(
    lambda_schedule: Sequence[Union[Dict[str, float], Sequence[float]]],
    context_params: Iterable[str],
) -> List[Dict[str, float]]:
    ctx_keys = set(context_params)
    states: List[Dict[str, float]] = []
    for item in lambda_schedule:
        if isinstance(item, dict):
            states.append({k: float(v) for k, v in item.items() if k in ctx_keys})
        else:
            vals = [float(v) for v in item]
            d: Dict[str, float] = {}
            if len(vals) >= 1 and "lambda_elec" in ctx_keys:
                d["lambda_elec"] = vals[0]
            if len(vals) >= 2 and "lambda_sterics" in ctx_keys:
                d["lambda_sterics"] = vals[1]
            if len(vals) >= 3 and "lambda_restraint" in ctx_keys:
                d["lambda_restraint"] = vals[2]
            states.append(d)
    return states


def run_hrex_leg(
    system: Any,
    positions_nm: np.ndarray,
    lambda_schedule: Sequence[Union[Dict[str, float], Sequence[float]]],
    *,
    n_iterations: int = 20,
    steps_per_iteration: int = 100,
    equilibration_iterations: int = 2,
    temperature_K: float = 300.0,
    timestep_fs: float = 2.0,
    friction_per_ps: float = 1.0,
    platform: str = "auto",
    minimize: bool = True,
    max_minimize_iters: int = 150,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run multi-state Hamiltonian Replica Exchange (HREX) in OpenMM and estimate ΔG via MBAR."""
    import openmm as mm
    from openmm import unit

    K = len(lambda_schedule)
    if K < 2:
        raise ValueError(f"lambda_schedule requires at least 2 states, got {K}")

    rng = np.random.default_rng(int(seed))
    plat = _select_openmm_platform(platform)
    integrator = mm.LangevinMiddleIntegrator(
        float(temperature_K) * unit.kelvin,
        float(friction_per_ps) / unit.picosecond,
        float(timestep_fs) * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(int(seed))
    ctx = mm.Context(system, integrator, plat)

    try:
        ctx_params = list(ctx.getParameters().keys())
        states = _normalize_lambda_schedule(lambda_schedule, ctx_params)

        def _set_state_params(st: Dict[str, float]) -> None:
            for k, v in st.items():
                ctx.setParameter(k, v)

        pos0 = np.asarray(positions_nm, dtype=np.float64) * unit.nanometer
        _set_state_params(states[0])
        ctx.setPositions(pos0)
        if minimize:
            mm.LocalEnergyMinimizer.minimize(
                ctx, 10.0 * unit.kilojoule_per_mole / unit.nanometer, int(max_minimize_iters)
            )
        base_state = ctx.getState(getPositions=True)
        base_pos = base_state.getPositions()
        base_box = base_state.getPeriodicBoxVectors()

        rep_pos: List[Any] = [base_pos for _ in range(K)]
        rep_box: List[Any] = [base_box for _ in range(K)]
        rep_vel: List[Any] = []
        for k in range(K):
            ctx.setPositions(rep_pos[k])
            ctx.setPeriodicBoxVectors(*rep_box[k])
            ctx.setVelocitiesToTemperature(float(temperature_K) * unit.kelvin, int(seed) + k + 1)
            rep_vel.append(ctx.getState(getVelocities=True).getVelocities())

        beta = 1.0 / (KB_KJ_MOL_K * float(temperature_K))
        u_blocks: List[np.ndarray] = []
        n_swap_attempts = 0
        n_swap_accepted = 0
        total_iters = int(equilibration_iterations) + int(n_iterations)

        for it in range(total_iters):
            # 1. Propagate each replica in its assigned state
            for k in range(K):
                _set_state_params(states[k])
                ctx.setPositions(rep_pos[k])
                ctx.setVelocities(rep_vel[k])
                ctx.setPeriodicBoxVectors(*rep_box[k])
                integrator.step(int(steps_per_iteration))
                st = ctx.getState(getPositions=True, getVelocities=True)
                rep_pos[k] = st.getPositions()
                rep_vel[k] = st.getVelocities()
                rep_box[k] = st.getPeriodicBoxVectors()

            # 2. Evaluate (K, K) energy matrix u_mat[l, k] = U_l(x_k) in kJ/mol
            u_mat = np.zeros((K, K), dtype=np.float64)
            for k in range(K):
                ctx.setPositions(rep_pos[k])
                ctx.setPeriodicBoxVectors(*rep_box[k])
                for l in range(K):
                    _set_state_params(states[l])
                    u_mat[l, k] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
                        unit.kilojoule_per_mole
                    )

            # 3. Neighbor Metropolis replica-exchange sweeps (with velocity rescaling if needed)
            offset = it % 2
            for _ in range(2):
                for k in range(offset, K - 1, 2):
                    n_swap_attempts += 1
                    d_red = beta * ((u_mat[k, k + 1] + u_mat[k + 1, k]) - (u_mat[k, k] + u_mat[k + 1, k + 1]))
                    if d_red <= 0.0 or float(rng.random()) < math.exp(-d_red):
                        n_swap_accepted += 1
                        rep_pos[k], rep_pos[k + 1] = rep_pos[k + 1], rep_pos[k]
                        rep_vel[k], rep_vel[k + 1] = rep_vel[k + 1], rep_vel[k]
                        rep_box[k], rep_box[k + 1] = rep_box[k + 1], rep_box[k]
                        u_mat[:, [k, k + 1]] = u_mat[:, [k + 1, k]]
                offset = 1 - offset

            if it >= int(equilibration_iterations):
                u_blocks.append(u_mat)

        u_kn = np.hstack(u_blocks)
        N_k = [int(n_iterations)] * K
        mbar = estimate_mbar(u_kn, N_k, beta=beta)
        O_mat = np.asarray(mbar["overlap_matrix"], dtype=np.float64)
        adj_overlaps = [float(O_mat[k, k + 1]) for k in range(K - 1)]
        min_adj = min(adj_overlaps) if adj_overlaps else 1.0
        dg = float(mbar["delta_F_0_to_last"])
        se = float(mbar["se_0_to_last"])

        return {
            "delta_g_kj_mol": dg,
            "se_kj_mol": se,
            "delta_g_kcal_mol": dg / KCAL_IN_KJ,
            "se_kcal_mol": se / KCAL_IN_KJ,
            "f_k_kj_mol": mbar["f_k"],
            "overlap_matrix": mbar["overlap_matrix"],
            "adjacent_overlaps": adj_overlaps,
            "min_adjacent_overlap": float(min_adj),
            "overlap_healthy": bool(min_adj >= 0.03),
            "acceptance_rate": float(n_swap_accepted / max(n_swap_attempts, 1)),
            "platform_used": plat.getName(),
            "n_states": K,
            "n_samples_per_state": int(n_iterations),
        }
    finally:
        del ctx
        del integrator


def run_abfe_cycle(
    complex_system: Any,
    complex_positions_nm: np.ndarray,
    ligand_indices: Sequence[int],
    solvent_system: Any,
    solvent_positions_nm: np.ndarray,
    solvent_ligand_indices: Sequence[int],
    *,
    anchors: Optional[BoreschAnchors] = None,
    net_charge_e: float = 0.0,
    box_length_nm: Optional[float] = None,
    complex_schedule: Optional[Sequence[Union[Dict[str, float], Sequence[float]]]] = None,
    solvent_schedule: Optional[Sequence[Union[Dict[str, float], Sequence[float]]]] = None,
    temperature_K: float = 300.0,
    n_iterations: int = 20,
    steps_per_iteration: int = 100,
    platform: str = "auto",
    softcore_alpha: float = 0.5,
    cutoff_nm: float = 0.85,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run full ABFE double-decoupling cycle (complex + solvent + Boresch + Rocklin)."""
    alc_complex, complex_info = build_alchemical_abfe_system(
        complex_system,
        ligand_indices,
        softcore_alpha=softcore_alpha,
        cutoff_nm=cutoff_nm,
        anchors=anchors,
        temperature_K=temperature_K,
    )
    alc_solvent, _ = build_alchemical_abfe_system(
        solvent_system,
        solvent_ligand_indices,
        softcore_alpha=softcore_alpha,
        cutoff_nm=cutoff_nm,
        anchors=None,
        temperature_K=temperature_K,
    )

    if complex_schedule is None:
        if anchors is not None:
            complex_schedule = [
                (1.0, 1.0, 0.0),
                (1.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (0.0, 1.0, 1.0),
                (0.0, 0.67, 1.0),
                (0.0, 0.33, 1.0),
                (0.0, 0.0, 1.0),
            ]
        else:
            complex_schedule = [(1.0, 1.0), (0.5, 1.0), (0.0, 1.0), (0.0, 0.67), (0.0, 0.33), (0.0, 0.0)]
    if solvent_schedule is None:
        solvent_schedule = [(1.0, 1.0), (0.5, 1.0), (0.0, 1.0), (0.0, 0.67), (0.0, 0.33), (0.0, 0.0)]

    complex_res = run_hrex_leg(
        alc_complex,
        complex_positions_nm,
        complex_schedule,
        n_iterations=n_iterations,
        steps_per_iteration=steps_per_iteration,
        temperature_K=temperature_K,
        platform=platform,
        seed=seed,
    )
    solvent_res = run_hrex_leg(
        alc_solvent,
        solvent_positions_nm,
        solvent_schedule,
        n_iterations=n_iterations,
        steps_per_iteration=steps_per_iteration,
        temperature_K=temperature_K,
        platform=platform,
        seed=seed + 100,
    )

    dg_boresch_restrain = (
        float(complex_info["restraint_info"]["delta_g_restrain_kj_mol"])
        if complex_info["restraint_info"] is not None
        else 0.0
    )
    rocklin_info = (
        rocklin_charge_correction_kj_mol(net_charge_e, box_length_nm, temperature_K=temperature_K)
        if abs(float(net_charge_e)) > 1e-6 and box_length_nm is not None
        else None
    )
    dg_rocklin = float(rocklin_info["delta_g_total_kj_mol"]) if rocklin_info is not None else 0.0

    dg_bind = (
        float(solvent_res["delta_g_kj_mol"])
        - float(complex_res["delta_g_kj_mol"])
        + dg_boresch_restrain
        + dg_rocklin
    )
    se_bind = math.sqrt(float(solvent_res["se_kj_mol"]) ** 2 + float(complex_res["se_kj_mol"]) ** 2)

    return {
        "delta_g_bind_kj_mol": float(dg_bind),
        "se_kj_mol": float(se_bind),
        "delta_g_bind_kcal_mol": float(dg_bind / KCAL_IN_KJ),
        "se_kcal_mol": float(se_bind / KCAL_IN_KJ),
        "complex_leg": complex_res,
        "solvent_leg": solvent_res,
        "delta_g_boresch_restrain_kj_mol": float(dg_boresch_restrain),
        "rocklin_correction": rocklin_info,
    }


def run_rbfe_ddg_cycle(
    lig_a: Any,
    lig_b: Any,
    mapping: Any,
    *,
    complex_env_system: Optional[Any] = None,
    complex_env_positions_nm: Optional[np.ndarray] = None,
    solvent_box_nm: Optional[Tuple[float, float, float]] = None,
    lambda_schedule: Optional[Sequence[Union[Dict[str, float], Sequence[float]]]] = None,
    temperature_K: float = 300.0,
    n_iterations: int = 15,
    steps_per_iteration: int = 80,
    equilibration_iterations: int = 2,
    platform: str = "auto",
    softcore_alpha: float = 0.5,
    cutoff_nm: float = 0.85,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run hybrid-topology RBFE `A -> B` HREX transformation in solvent (and complex if provided)."""
    if lambda_schedule is None:
        lambda_schedule = [
            (0.0, 0.0),
            (0.25, 0.25),
            (0.5, 0.5),
            (0.75, 0.75),
            (1.0, 1.0),
        ]

    solv_sys, solv_info = build_hybrid_rbfe_system(
        lig_a,
        lig_b,
        mapping,
        solvent_box_nm=solvent_box_nm,
        cutoff_nm=cutoff_nm,
        softcore_alpha=softcore_alpha,
    )
    solv_res = run_hrex_leg(
        solv_sys,
        solv_info["positions_nm"],
        lambda_schedule,
        n_iterations=n_iterations,
        steps_per_iteration=steps_per_iteration,
        equilibration_iterations=equilibration_iterations,
        temperature_K=temperature_K,
        platform=platform,
        seed=seed,
    )

    complex_res: Optional[Dict[str, Any]] = None
    if complex_env_system is not None:
        cpx_sys, cpx_info = build_hybrid_rbfe_system(
            lig_a,
            lig_b,
            mapping,
            env_system=complex_env_system,
            env_positions_nm=complex_env_positions_nm,
            cutoff_nm=cutoff_nm,
            softcore_alpha=softcore_alpha,
        )
        complex_res = run_hrex_leg(
            cpx_sys,
            cpx_info["positions_nm"],
            lambda_schedule,
            n_iterations=n_iterations,
            steps_per_iteration=steps_per_iteration,
            equilibration_iterations=equilibration_iterations,
            temperature_K=temperature_K,
            platform=platform,
            seed=seed + 100,
        )
        ddg = float(complex_res["delta_g_kj_mol"]) - float(solv_res["delta_g_kj_mol"])
        se = math.sqrt(float(complex_res["se_kj_mol"]) ** 2 + float(solv_res["se_kj_mol"]) ** 2)
        min_ov = min(float(complex_res["min_adjacent_overlap"]), float(solv_res["min_adjacent_overlap"]))
    else:
        ddg = float(solv_res["delta_g_kj_mol"])
        se = float(solv_res["se_kj_mol"])
        min_ov = float(solv_res["min_adjacent_overlap"])

    return {
        "ddg_kj_mol": float(ddg),
        "se_kj_mol": float(se),
        "ddg_kcal_mol": float(ddg / KCAL_IN_KJ),
        "se_kcal_mol": float(se / KCAL_IN_KJ),
        "delta_g_solvent_kj_mol": float(solv_res["delta_g_kj_mol"]),
        "se_solvent_kj_mol": float(solv_res["se_kj_mol"]),
        "solvent_leg": solv_res,
        "complex_leg": complex_res,
        "min_adjacent_overlap": float(min_ov),
        "overlap_healthy": bool(min_ov >= 0.03),
    }


def solve_perturbation_network_mle(
    edges: Sequence[Tuple[str, str, float, float]],
) -> Dict[str, Any]:
    """Weighted least-squares / MLE solver for RBFE perturbation graphs (`ddg = G_b - G_a`)."""
    if not edges:
        raise ValueError("edges must be non-empty")

    nodes = sorted({str(u) for u, _, _, _ in edges} | {str(v) for _, v, _, _ in edges})
    idx_map = {name: i for i, name in enumerate(nodes)}
    n_nodes = len(nodes)
    n_edges = len(edges)

    A = np.zeros((n_edges, n_nodes), dtype=np.float64)
    y = np.zeros(n_edges, dtype=np.float64)
    w = np.zeros(n_edges, dtype=np.float64)

    for e, (u, v, ddg, se) in enumerate(edges):
        se_val = float(se)
        if not math.isfinite(se_val) or se_val <= 0.0:
            raise ValueError(f"Edge ({u}, {v}) must have positive finite standard error, got {se}")
        A[e, idx_map[str(u)]] = -1.0
        A[e, idx_map[str(v)]] = 1.0
        y[e] = float(ddg)
        w[e] = 1.0 / (se_val * se_val)

    # Normal equations L = A^T W A with mean-zero gauge via Moore-Penrose pseudoinverse
    AW = A.T * w[None, :]
    L = AW @ A
    cov = np.linalg.pinv(L, rcond=1e-12)
    g = cov @ (AW @ y)
    g -= np.mean(g)

    pred = A @ g
    residuals = y - pred
    rmse = float(np.sqrt(np.mean(residuals * residuals)))
    chi2 = float(np.sum(w * (residuals * residuals)))
    dof = max(n_edges - max(n_nodes - 1, 1), 1)

    return {
        "ligands": nodes,
        "delta_g_kj_mol": {name: float(g[i]) for i, name in enumerate(nodes)},
        "se_kj_mol": {name: float(math.sqrt(max(float(cov[i, i]), 0.0))) for i, name in enumerate(nodes)},
        "covariance_matrix": cov.tolist(),
        "edge_predictions_kj_mol": [float(v) for v in pred],
        "edge_residuals_kj_mol": [float(r) for r in residuals],
        "cycle_closure_rmse_kj_mol": rmse,
        "chi2": chi2,
        "reduced_chi2": float(chi2 / dof),
    }


__all__ = [
    "BoreschAnchors",
    "add_boresch_restraints",
    "build_alchemical_abfe_system",
    "build_hybrid_rbfe_system",
    "rocklin_charge_correction_kj_mol",
    "run_abfe_cycle",
    "run_hrex_leg",
    "run_rbfe_ddg_cycle",
    "select_boresch_anchors",
    "solve_perturbation_network_mle",
]
