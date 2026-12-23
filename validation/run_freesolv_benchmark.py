"""FreeSolv v0.52 Explicit-Water Hydration Free Energy (ΔG_hyd) Benchmark.

Computes real TIP3P explicit-water alchemical hydration free energies at 300 K, 1 bar
(NPT via MonteCarloBarostat, PME rcut=0.85 nm, 2 fs LangevinMiddleIntegrator) on OpenMM CPU
for 4 classic neutral FreeSolv molecules using OPLS-AA parameters:
  1. Methane  (CH4,    exp +2.00 kcal/mol)
  2. Ethane   (C2H6,   exp +1.83 kcal/mol)
  3. Methanol (CH3OH,  exp -5.11 kcal/mol)
  4. Ethanol  (C2H5OH, exp -5.01 kcal/mol)

Uses an 11-window staged decoupling schedule (electrostatics off first, then Beutler
soft-core solute-water LJ off) + exact gas-phase electrostatics leg so intraligand terms
cancel cleanly, solved via `biology_mm.phase5_alchemical.estimate_mbar`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from biology_mm.phase5_alchemical import estimate_mbar

TEMPERATURE_K = 300.0
PRESSURE_BAR = 1.0
TIMESTEP_PS = 0.002
FRICTION_PER_PS = 1.0
RCUT_NM = 0.85
KJ_PER_KCAL = 4.184
R_KJ_MOL_K = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoules_per_mole / unit.kelvin)
BETA = 1.0 / (R_KJ_MOL_K * TEMPERATURE_K)

# 11-window staged alchemical decoupling protocol: (lambda_elec, lambda_lj)
LAMBDA_WINDOWS: List[Tuple[float, float]] = [
    (1.0, 1.0),
    (0.75, 1.0),
    (0.5, 1.0),
    (0.25, 1.0),
    (0.0, 1.0),
    (0.0, 0.85),
    (0.0, 0.70),
    (0.0, 0.50),
    (0.0, 0.30),
    (0.0, 0.15),
    (0.0, 0.0),
]
VAC_ELEC_LAMBDAS: List[float] = [1.0, 0.75, 0.5, 0.25, 0.0]

EQUIL_STEPS = 10_000   # 20 ps at 2 fs
PROD_STEPS = 30_000    # 60 ps at 2 fs
SNAP_INTERVAL = 200    # 150 snapshots (every 0.4 ps)
N_SNAPS = PROD_STEPS // SNAP_INTERVAL


@dataclass(frozen=True)
class SoluteSpec:
    name: str
    formula: str
    dg_exp_kcal: float
    names: Tuple[str, ...]
    elements: Tuple[str, ...]
    masses: Tuple[float, ...]
    charges: Tuple[float, ...]
    sigmas_nm: Tuple[float, ...]
    epsilons_kj: Tuple[float, ...]
    positions_nm: Tuple[Tuple[float, float, float], ...]
    bonds: Tuple[Tuple[int, int, float, float], ...]       # (i, j, r0_nm, k_kj_nm2)
    angles: Tuple[Tuple[int, int, int, float, float], ...] # (i, j, k, theta0_deg, k_kj_rad2)
    torsions: Tuple[Tuple[int, int, int, int, int, float, float], ...]  # (i,j,k,l, n, phase_deg, k_kj)


def _rot_vec_about_x(v: Tuple[float, float, float], deg: float) -> Tuple[float, float, float]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (v[0], c * v[1] - s * v[2], s * v[1] + c * v[2])


def build_solute_specs() -> List[SoluteSpec]:
    """Construct exact OPLS-AA solute topologies and 3D geometries."""
    # OPLS-AA bonded force constants converted to OpenMM units:
    # k_bond = 2 * Kr(kcal/mol/A^2) * 418.4, k_angle = 2 * Kth(kcal/mol/rad^2) * 4.184
    k_ch = 284512.0   # r0 = 0.1090 nm
    k_cc = 224262.4   # r0 = 0.1529 nm
    k_co = 267776.0   # r0 = 0.1410 nm
    k_oh = 462750.4   # r0 = 0.0945 nm

    k_hch = 276.144   # 107.8 deg
    k_cch = 313.800   # 110.7 deg
    k_hco = 292.880   # 109.5 deg
    k_cco = 418.400   # 109.5 deg
    k_coh = 460.240   # 108.5 deg

    k_hc_ct_ct_hc = 0.6276    # V3 = 0.300 kcal/mol
    k_hc_ct_ct_oh = 0.979056  # V3 = 0.468 kcal/mol
    k_hc_ct_oh_ho = 0.736384  # V3 = 0.352 kcal/mol

    # 1. Methane (CH4)
    d_tet = 0.1090 / math.sqrt(3.0)
    ch4 = SoluteSpec(
        name="methane",
        formula="CH4",
        dg_exp_kcal=2.00,
        names=("C", "H1", "H2", "H3", "H4"),
        elements=("C", "H", "H", "H", "H"),
        masses=(12.011, 1.008, 1.008, 1.008, 1.008),
        charges=(-0.24, 0.06, 0.06, 0.06, 0.06),
        sigmas_nm=(0.350, 0.250, 0.250, 0.250, 0.250),
        epsilons_kj=(0.276144, 0.12552, 0.12552, 0.12552, 0.12552),
        positions_nm=(
            (0.0, 0.0, 0.0),
            (d_tet, d_tet, d_tet),
            (d_tet, -d_tet, -d_tet),
            (-d_tet, d_tet, -d_tet),
            (-d_tet, -d_tet, d_tet),
        ),
        bonds=(
            (0, 1, 0.1090, k_ch),
            (0, 2, 0.1090, k_ch),
            (0, 3, 0.1090, k_ch),
            (0, 4, 0.1090, k_ch),
        ),
        angles=tuple(
            (i, 0, j, 107.8, k_hch)
            for i in range(1, 5)
            for j in range(i + 1, 5)
        ),
        torsions=(),
    )

    # 2. Ethane (C2H6)
    r_cc = 0.1529
    r_ch = 0.1090
    th_cch = math.radians(110.7)
    dx_h = r_ch * math.cos(math.pi - th_cch)
    rad_h = r_ch * math.sin(math.pi - th_cch)
    c1_x = -0.5 * r_cc
    c2_x = 0.5 * r_cc
    h_c1 = [_rot_vec_about_x((c1_x + dx_h, rad_h, 0.0), a) for a in (0.0, 120.0, 240.0)]
    h_c2 = [_rot_vec_about_x((c2_x - dx_h, rad_h, 0.0), a) for a in (60.0, 180.0, 300.0)]
    c2h6 = SoluteSpec(
        name="ethane",
        formula="C2H6",
        dg_exp_kcal=1.83,
        names=("C1", "C2", "H1", "H2", "H3", "H4", "H5", "H6"),
        elements=("C", "C", "H", "H", "H", "H", "H", "H"),
        masses=(12.011, 12.011) + (1.008,) * 6,
        charges=(-0.18, -0.18) + (0.06,) * 6,
        sigmas_nm=(0.350, 0.350) + (0.250,) * 6,
        epsilons_kj=(0.276144, 0.276144) + (0.12552,) * 6,
        positions_nm=((c1_x, 0.0, 0.0), (c2_x, 0.0, 0.0)) + tuple(h_c1) + tuple(h_c2),
        bonds=(
            (0, 1, 0.1529, k_cc),
            (0, 2, 0.1090, k_ch),
            (0, 3, 0.1090, k_ch),
            (0, 4, 0.1090, k_ch),
            (1, 5, 0.1090, k_ch),
            (1, 6, 0.1090, k_ch),
            (1, 7, 0.1090, k_ch),
        ),
        angles=(
            tuple((i, 0, j, 107.8, k_hch) for i in (2, 3, 4) for j in (2, 3, 4) if i < j)
            + tuple((i, 1, j, 107.8, k_hch) for i in (5, 6, 7) for j in (5, 6, 7) if i < j)
            + tuple((1, 0, i, 110.7, k_cch) for i in (2, 3, 4))
            + tuple((0, 1, j, 110.7, k_cch) for j in (5, 6, 7))
        ),
        torsions=tuple(
            (i, 0, 1, j, 3, 0.0, k_hc_ct_ct_hc)
            for i in (2, 3, 4)
            for j in (5, 6, 7)
        ),
    )

    # 3. Methanol (CH3OH)
    r_co = 0.1410
    r_oh = 0.0945
    th_hco = math.radians(109.5)
    th_coh = math.radians(108.5)
    dx_hc = r_ch * math.cos(math.pi - th_hco)
    rad_hc = r_ch * math.sin(math.pi - th_hco)
    hc_meoh = [_rot_vec_about_x((dx_hc, rad_hc, 0.0), a) for a in (0.0, 120.0, 240.0)]
    ho_pos = (
        r_co - r_oh * math.cos(th_coh),
        -r_oh * math.sin(th_coh),
        0.0,
    )
    ch3oh = SoluteSpec(
        name="methanol",
        formula="CH3OH",
        dg_exp_kcal=-5.11,
        names=("C", "H1", "H2", "H3", "O", "HO"),
        elements=("C", "H", "H", "H", "O", "H"),
        masses=(12.011, 1.008, 1.008, 1.008, 15.9994, 1.008),
        charges=(0.145, 0.04, 0.04, 0.04, -0.683, 0.418),
        sigmas_nm=(0.350, 0.250, 0.250, 0.250, 0.312, 0.0),
        epsilons_kj=(0.276144, 0.12552, 0.12552, 0.12552, 0.71128, 0.0),
        positions_nm=((0.0, 0.0, 0.0),) + tuple(hc_meoh) + ((r_co, 0.0, 0.0), ho_pos),
        bonds=(
            (0, 1, 0.1090, k_ch),
            (0, 2, 0.1090, k_ch),
            (0, 3, 0.1090, k_ch),
            (0, 4, 0.1410, k_co),
            (4, 5, 0.0945, k_oh),
        ),
        angles=(
            (1, 0, 2, 107.8, k_hch),
            (1, 0, 3, 107.8, k_hch),
            (2, 0, 3, 107.8, k_hch),
            (1, 0, 4, 109.5, k_hco),
            (2, 0, 4, 109.5, k_hco),
            (3, 0, 4, 109.5, k_hco),
            (0, 4, 5, 108.5, k_coh),
        ),
        torsions=(
            (1, 0, 4, 5, 3, 0.0, k_hc_ct_oh_ho),
            (2, 0, 4, 5, 3, 0.0, k_hc_ct_oh_ho),
            (3, 0, 4, 5, 3, 0.0, k_hc_ct_oh_ho),
        ),
    )

    # 4. Ethanol (C2H5OH)
    # Place CT2 at origin, CT3 along -x (-0.1529, 0, 0), O in +x,+y plane at 109.5 deg
    th_cco = math.radians(109.5)
    ct3 = (-r_cc, 0.0, 0.0)
    ct2 = (0.0, 0.0, 0.0)
    ox = r_co * math.cos(math.pi - th_cco)
    oy = r_co * math.sin(math.pi - th_cco)
    o_pos = (ox, oy, 0.0)
    # HO trans to CT3: C-O direction unit vector
    ux, uy = ox / r_co, oy / r_co
    # Rotate (ux, uy) by -(180 - 108.5) = -71.5 deg in xy plane for trans HO
    ang_ho = math.atan2(uy, ux) - (math.pi - th_coh)
    ho_et = (ox + r_oh * math.cos(ang_ho), oy + r_oh * math.sin(ang_ho), 0.0)
    # 3 H on CT3 staggered wrt O (which is at 0 deg around x) -> 60, 180, 300 deg
    h_ct3 = [_rot_vec_about_x((-r_cc + dx_h, rad_h, 0.0), a) for a in (60.0, 180.0, 300.0)]
    # 2 H on CT2 at +/-120 deg from O (0 deg) around x, angle 110.7 with CT3
    h_ct2 = [_rot_vec_about_x((-dx_h, rad_h, 0.0), a) for a in (120.0, 240.0)]

    # Atom indices: 0=CT3, 1=CT2, 2=H1,3=H2,4=H3 (on CT3), 5=H4,6=H5 (on CT2), 7=O, 8=HO
    c2h5oh = SoluteSpec(
        name="ethanol",
        formula="C2H5OH",
        dg_exp_kcal=-5.01,
        names=("CT3", "CT2", "H1", "H2", "H3", "H4", "H5", "O", "HO"),
        elements=("C", "C", "H", "H", "H", "H", "H", "O", "H"),
        masses=(12.011, 12.011) + (1.008,) * 5 + (15.9994, 1.008),
        charges=(-0.18, 0.145, 0.06, 0.06, 0.06, 0.06, 0.06, -0.683, 0.418),
        sigmas_nm=(0.350, 0.350) + (0.250,) * 5 + (0.312, 0.0),
        epsilons_kj=(0.276144, 0.276144) + (0.12552,) * 5 + (0.71128, 0.0),
        positions_nm=(ct3, ct2) + tuple(h_ct3) + tuple(h_ct2) + (o_pos, ho_et),
        bonds=(
            (0, 1, 0.1529, k_cc),
            (0, 2, 0.1090, k_ch),
            (0, 3, 0.1090, k_ch),
            (0, 4, 0.1090, k_ch),
            (1, 5, 0.1090, k_ch),
            (1, 6, 0.1090, k_ch),
            (1, 7, 0.1410, k_co),
            (7, 8, 0.0945, k_oh),
        ),
        angles=(
            (2, 0, 3, 107.8, k_hch),
            (2, 0, 4, 107.8, k_hch),
            (3, 0, 4, 107.8, k_hch),
            (1, 0, 2, 110.7, k_cch),
            (1, 0, 3, 110.7, k_cch),
            (1, 0, 4, 110.7, k_cch),
            (5, 1, 6, 107.8, k_hch),
            (0, 1, 5, 110.7, k_cch),
            (0, 1, 6, 110.7, k_cch),
            (5, 1, 7, 109.5, k_hco),
            (6, 1, 7, 109.5, k_hco),
            (0, 1, 7, 109.5, k_cco),
            (1, 7, 8, 108.5, k_coh),
        ),
        torsions=(
            tuple((i, 0, 1, j, 3, 0.0, k_hc_ct_ct_hc) for i in (2, 3, 4) for j in (5, 6))
            + tuple((i, 0, 1, 7, 3, 0.0, k_hc_ct_ct_oh) for i in (2, 3, 4))
            + ((5, 1, 7, 8, 3, 0.0, k_hc_ct_oh_ho), (6, 1, 7, 8, 3, 0.0, k_hc_ct_oh_ho))
            + (
                # CT-CT-OH-HO: V1=-0.356, V2=-0.174, V3=0.492 kcal/mol
                (0, 1, 7, 8, 1, 180.0, 0.356 * 0.5 * KJ_PER_KCAL),
                (0, 1, 7, 8, 2, 0.0, 0.174 * 0.5 * KJ_PER_KCAL),
                (0, 1, 7, 8, 3, 0.0, 0.492 * 0.5 * KJ_PER_KCAL),
            )
        ),
    )

    specs = [ch4, c2h6, ch3oh, c2h5oh]
    for sp in specs:
        q_sum = sum(sp.charges)
        assert abs(q_sum) < 1e-12, f"{sp.name} total charge {q_sum} != 0"
    return specs


def _bond_graph_distances(n_atoms: int, bonds: Sequence[Tuple[int, int, float, float]]) -> np.ndarray:
    adj: List[List[int]] = [[] for _ in range(n_atoms)]
    for i, j, _, _ in bonds:
        adj[i].append(j)
        adj[j].append(i)
    dist = np.full((n_atoms, n_atoms), 999, dtype=int)
    for s in range(n_atoms):
        dist[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[s, v] > dist[s, u] + 1:
                    dist[s, v] = dist[s, u] + 1
                    q.append(v)
    return dist


def _add_solute_bonded_forces(
    system: mm.System,
    spec: SoluteSpec,
    offset: int,
    bond_force: mm.HarmonicBondForce,
    angle_force: mm.HarmonicAngleForce,
    torsion_force: mm.PeriodicTorsionForce,
) -> None:
    for i, j, r0, k in spec.bonds:
        if spec.elements[i] == "H" or spec.elements[j] == "H":
            system.addConstraint(offset + i, offset + j, r0)
        else:
            bond_force.addBond(offset + i, offset + j, r0, k)
    for i, j, k_idx, th0_deg, k in spec.angles:
        angle_force.addAngle(offset + i, offset + j, offset + k_idx, math.radians(th0_deg), k)
    for i, j, k_idx, l_idx, n_per, phase_deg, k in spec.torsions:
        torsion_force.addTorsion(
            offset + i, offset + j, offset + k_idx, offset + l_idx,
            n_per, math.radians(phase_deg), k,
        )


def build_solvated_system(
    spec: SoluteSpec,
    n_waters: int,
    water_positions_nm: List[mm.Vec3],
    box_vectors_nm: Tuple[mm.Vec3, mm.Vec3, mm.Vec3],
) -> Tuple[mm.System, List[mm.Vec3]]:
    """Build OpenMM solvated System with TIP3P waters + OPLS-AA solute and Beutler soft-core LJ."""
    ff = app.ForceField("amber14/tip3p.xml")
    wat_top = app.Topology()
    chain = wat_top.addChain()
    for _ in range(n_waters):
        res = wat_top.addResidue("HOH", chain)
        o_atom = wat_top.addAtom("O", app.Element.getBySymbol("O"), res)
        h1_atom = wat_top.addAtom("H1", app.Element.getBySymbol("H"), res)
        h2_atom = wat_top.addAtom("H2", app.Element.getBySymbol("H"), res)
        wat_top.addBond(o_atom, h1_atom)
        wat_top.addBond(o_atom, h2_atom)
    wat_top.setPeriodicBoxVectors(box_vectors_nm)

    system = ff.createSystem(
        wat_top,
        nonbondedMethod=app.PME,
        nonbondedCutoff=RCUT_NM * unit.nanometer,
        constraints=app.HBonds,
    )
    n_water_atoms = system.getNumParticles()
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    bond_force = [f for f in system.getForces() if isinstance(f, mm.HarmonicBondForce)][0]
    angle_force = [f for f in system.getForces() if isinstance(f, mm.HarmonicAngleForce)][0]
    torsion_force = mm.PeriodicTorsionForce()
    system.addForce(torsion_force)

    nb.addGlobalParameter("lambda_elec", 1.0)
    nb.setUseDispersionCorrection(True)

    # CustomNonbondedForce for solute-water Beutler soft-core LJ
    cnb = mm.CustomNonbondedForce(
        "4*lambda_lj*eps*z*(z-1); "
        "z=sig^6/(r^6 + 0.5*(1-lambda_lj)^2*sig^6); "
        "sig=0.5*(sig1+sig2); "
        "eps=sqrt(eps1*eps2)"
    )
    cnb.addGlobalParameter("lambda_lj", 1.0)
    cnb.addPerParticleParameter("sig")
    cnb.addPerParticleParameter("eps")
    cnb.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    cnb.setCutoffDistance(RCUT_NM * unit.nanometer)
    cnb.setUseLongRangeCorrection(True)

    for i in range(n_water_atoms):
        _, sig, eps = nb.getParticleParameters(i)
        cnb.addParticle([sig, eps])
    for idx in range(nb.getNumExceptions()):
        p1, p2, _, _, _ = nb.getExceptionParameters(idx)
        cnb.addExclusion(p1, p2)

    # Add solute particles at indices n_water_atoms .. n_water_atoms + n_solute - 1
    n_sol = len(spec.names)
    for i in range(n_sol):
        system.addParticle(spec.masses[i])
        # Zero q and eps in NonbondedForce; scale q by lambda_elec via offset
        nb.addParticle(0.0, spec.sigmas_nm[i], 0.0)
        nb.addParticleParameterOffset("lambda_elec", n_water_atoms + i, spec.charges[i], 0.0, 0.0)
        cnb.addParticle([spec.sigmas_nm[i], spec.epsilons_kj[i]])

    _add_solute_bonded_forces(system, spec, n_water_atoms, bond_force, angle_force, torsion_force)

    # Solute internal 1-2, 1-3 exclusions and 1-4 OPLS exceptions (coul14=0.5, lj14=0.5)
    dist = _bond_graph_distances(n_sol, spec.bonds)
    for i in range(n_sol):
        for j in range(i + 1, n_sol):
            d = dist[i, j]
            ai, aj = n_water_atoms + i, n_water_atoms + j
            if d in (1, 2):
                nb.addException(ai, aj, 0.0, 1.0, 0.0)
                cnb.addExclusion(ai, aj)
            elif d == 3:
                qprod = 0.5 * spec.charges[i] * spec.charges[j]
                sig14 = 0.5 * (spec.sigmas_nm[i] + spec.sigmas_nm[j])
                eps14 = 0.5 * math.sqrt(max(spec.epsilons_kj[i] * spec.epsilons_kj[j], 0.0))
                nb.addException(ai, aj, qprod, sig14, eps14)
                cnb.addExclusion(ai, aj)

    solute_set = set(range(n_water_atoms, n_water_atoms + n_sol))
    water_set = set(range(n_water_atoms))
    cnb.addInteractionGroup(solute_set, water_set)
    system.addForce(cnb)
    system.addForce(mm.MonteCarloBarostat(PRESSURE_BAR * unit.bar, TEMPERATURE_K * unit.kelvin, 25))

    # Center solute at box center
    box_center = 0.5 * (box_vectors_nm[0] + box_vectors_nm[1] + box_vectors_nm[2])
    sol_arr = np.asarray(spec.positions_nm, dtype=np.float64)
    sol_arr = sol_arr - np.mean(sol_arr, axis=0, keepdims=True)
    sol_vecs = [
        mm.Vec3(box_center[0] + float(p[0]), box_center[1] + float(p[1]), box_center[2] + float(p[2]))
        for p in sol_arr
    ]
    all_positions = list(water_positions_nm) + sol_vecs
    return system, all_positions


def prepare_solvated_box(spec: SoluteSpec, target_waters: int = 280) -> Tuple[int, List[mm.Vec3], Tuple[mm.Vec3, mm.Vec3, mm.Vec3]]:
    """Create and pre-equilibrate (minimize + 5 ps NPT) a ~280-water TIP3P box around solute."""
    ff = app.ForceField("amber14/tip3p.xml")
    box_edge = 2.09
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(
        ff,
        model="tip3p",
        boxSize=mm.Vec3(box_edge, box_edge, box_edge) * unit.nanometer,
    )
    raw_pos = np.asarray([[v.x, v.y, v.z] for v in mod.positions.value_in_unit(unit.nanometer)])
    box_vecs = mod.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    box_diag = np.array([box_vecs[0][0], box_vecs[1][1], box_vecs[2][2]])
    box_center = 0.5 * box_diag

    sol_arr = np.asarray(spec.positions_nm, dtype=np.float64)
    sol_arr = sol_arr - np.mean(sol_arr, axis=0, keepdims=True) + box_center[None, :]

    # Keep non-overlapping waters (O-solute min distance >= 0.22 nm)
    kept_waters: List[mm.Vec3] = []
    n_raw_wat = len(raw_pos) // 3
    dists_to_sol = []
    for w in range(n_raw_wat):
        o_pos = raw_pos[3 * w]
        diff = o_pos[None, :] - sol_arr
        diff -= np.round(diff / box_diag[None, :]) * box_diag[None, :]
        min_d = float(np.min(np.linalg.norm(diff, axis=1)))
        dists_to_sol.append((min_d, w))

    # Remove overlapping waters first; if still > target_waters+4, keep closest-density uniform set
    valid = [(d, w) for d, w in dists_to_sol if d >= 0.22]
    if len(valid) > target_waters + 3:
        # Remove farthest waters slightly to stay near ~280 waters
        valid.sort(key=lambda item: item[0])
        valid = valid[:target_waters]
    for _, w in sorted(valid, key=lambda item: item[1]):
        for a in range(3):
            p = raw_pos[3 * w + a]
            kept_waters.append(mm.Vec3(float(p[0]), float(p[1]), float(p[2])))
    n_wat = len(kept_waters) // 3
    bv = (
        mm.Vec3(float(box_diag[0]), 0.0, 0.0),
        mm.Vec3(0.0, float(box_diag[1]), 0.0),
        mm.Vec3(0.0, 0.0, float(box_diag[2])),
    )

    # Pre-equilibrate 5 ps in coupled state (lambda_elec=1, lambda_lj=1) so density relaxes cleanly
    system, init_pos = build_solvated_system(spec, n_wat, kept_waters, bv)
    integ = mm.LangevinMiddleIntegrator(TEMPERATURE_K * unit.kelvin, FRICTION_PER_PS / unit.picosecond, TIMESTEP_PS * unit.picosecond)
    integ.setRandomNumberSeed(42)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"), {"Threads": "2"})
    ctx.setPositions(init_pos)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=200)
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    integ.step(2500)  # 5 ps NPT relaxation
    st = ctx.getState(getPositions=True)
    eq_pos_all = st.getPositions().value_in_unit(unit.nanometer)
    eq_bv = st.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    # Extract equilibrated water positions and update spec positions implicitly via full init_pos?
    # Keep water positions + let build_solvated_system recenter solute or pass eq_pos_all directly!
    return n_wat, [mm.Vec3(p[0], p[1], p[2]) for p in eq_pos_all], (
        mm.Vec3(eq_bv[0][0], eq_bv[0][1], eq_bv[0][2]),
        mm.Vec3(eq_bv[1][0], eq_bv[1][1], eq_bv[1][2]),
        mm.Vec3(eq_bv[2][0], eq_bv[2][1], eq_bv[2][2]),
    )


def _run_solvent_window_task(args: Tuple[SoluteSpec, int, List[mm.Vec3], Tuple[mm.Vec3, mm.Vec3, mm.Vec3], int, int]) -> Tuple[str, int, np.ndarray]:
    """Run one (molecule, lambda-window) NPT simulation and evaluate u_k across all 11 lambda states."""
    spec, n_wat, init_all_pos, bv, win_idx, seed = args
    system, _ = build_solvated_system(spec, n_wat, init_all_pos[: 3 * n_wat], bv)
    lam_elec, lam_lj = LAMBDA_WINDOWS[win_idx]

    integ = mm.LangevinMiddleIntegrator(
        TEMPERATURE_K * unit.kelvin,
        FRICTION_PER_PS / unit.picosecond,
        TIMESTEP_PS * unit.picosecond,
    )
    integ.setRandomNumberSeed(seed)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"), {"Threads": "2"})
    ctx.setPositions(init_all_pos)
    ctx.setParameter("lambda_elec", lam_elec)
    ctx.setParameter("lambda_lj", lam_lj)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=100)
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, seed)

    # 20 ps equilibration
    integ.step(EQUIL_STEPS)

    # 60 ps production, collecting 150 snapshots
    snaps_pos = []
    snaps_bv = []
    for _ in range(N_SNAPS):
        integ.step(SNAP_INTERVAL)
        st = ctx.getState(getPositions=True)
        snaps_pos.append(st.getPositions(asNumpy=True))
        snaps_bv.append(st.getPeriodicBoxVectors())

    # Evaluate reduced potential matrix chunk (K, N_SNAPS) in kJ/mol
    k_states = len(LAMBDA_WINDOWS)
    u_chunk = np.zeros((k_states, N_SNAPS), dtype=np.float64)
    p_bar_unit = PRESSURE_BAR * unit.bar
    for n in range(N_SNAPS):
        bvec = snaps_bv[n]
        ctx.setPeriodicBoxVectors(bvec[0], bvec[1], bvec[2])
        ctx.setPositions(snaps_pos[n])
        vol = bvec[0][0] * bvec[1][1] * bvec[2][2]
        pv_kj_mol = (p_bar_unit * vol * unit.AVOGADRO_CONSTANT_NA).value_in_unit(unit.kilojoules_per_mole)
        for k, (le, ll) in enumerate(LAMBDA_WINDOWS):
            ctx.setParameter("lambda_elec", le)
            ctx.setParameter("lambda_lj", ll)
            pot_kj = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
            u_chunk[k, n] = pot_kj + pv_kj_mol

    return spec.name, win_idx, u_chunk


def run_vacuum_leg(spec: SoluteSpec, base_seed: int) -> Dict[str, Any]:
    """Run exact gas-phase electrostatics leg (5 lambda_elec windows) for intraligand cancellation."""
    n_sol = len(spec.names)
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    nb.addGlobalParameter("lambda_elec", 1.0)
    bond_force = mm.HarmonicBondForce()
    angle_force = mm.HarmonicAngleForce()
    torsion_force = mm.PeriodicTorsionForce()
    system.addForce(bond_force)
    system.addForce(angle_force)
    system.addForce(torsion_force)
    system.addForce(nb)

    for i in range(n_sol):
        system.addParticle(spec.masses[i])
        nb.addParticle(0.0, spec.sigmas_nm[i], 0.0)
        nb.addParticleParameterOffset("lambda_elec", i, spec.charges[i], 0.0, 0.0)

    _add_solute_bonded_forces(system, spec, 0, bond_force, angle_force, torsion_force)

    dist = _bond_graph_distances(n_sol, spec.bonds)
    for i in range(n_sol):
        for j in range(i + 1, n_sol):
            d = dist[i, j]
            if d in (1, 2):
                nb.addException(i, j, 0.0, 1.0, 0.0)
            elif d == 3:
                qprod = 0.5 * spec.charges[i] * spec.charges[j]
                sig14 = 0.5 * (spec.sigmas_nm[i] + spec.sigmas_nm[j])
                eps14 = 0.5 * math.sqrt(max(spec.epsilons_kj[i] * spec.epsilons_kj[j], 0.0))
                nb.addException(i, j, qprod, sig14, eps14)

    k_vac = len(VAC_ELEC_LAMBDAS)
    u_vac = np.zeros((k_vac, k_vac * N_SNAPS), dtype=np.float64)
    init_pos = [mm.Vec3(p[0], p[1], p[2]) for p in spec.positions_nm]

    for w_idx, le_w in enumerate(VAC_ELEC_LAMBDAS):
        integ = mm.LangevinMiddleIntegrator(
            TEMPERATURE_K * unit.kelvin,
            FRICTION_PER_PS / unit.picosecond,
            TIMESTEP_PS * unit.picosecond,
        )
        integ.setRandomNumberSeed(base_seed + w_idx)
        ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"), {"Threads": "1"})
        ctx.setPositions(init_pos)
        ctx.setParameter("lambda_elec", le_w)
        mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=100)
        ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, base_seed + w_idx)
        integ.step(EQUIL_STEPS)

        col_offset = w_idx * N_SNAPS
        for n in range(N_SNAPS):
            integ.step(SNAP_INTERVAL)
            for k, le_k in enumerate(VAC_ELEC_LAMBDAS):
                ctx.setParameter("lambda_elec", le_k)
                u_vac[k, col_offset + n] = (
                    ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
                )
            ctx.setParameter("lambda_elec", le_w)

    return estimate_mbar(u_vac, [N_SNAPS] * k_vac, beta=BETA)


def main() -> None:
    t_start = time.perf_counter()
    specs = build_solute_specs()

    # Prepare pre-equilibrated ~280-water boxes for all 4 molecules
    prep_boxes: Dict[str, Tuple[int, List[mm.Vec3], Tuple[mm.Vec3, mm.Vec3, mm.Vec3]]] = {}
    tasks = []
    for m_idx, sp in enumerate(specs):
        n_wat, eq_pos_all, bv = prepare_solvated_box(sp, target_waters=280)
        prep_boxes[sp.name] = (n_wat, eq_pos_all, bv)
        print(f"Prepared {sp.name} ({sp.formula}): {n_wat} TIP3P waters, box={bv[0][0]:.3f} nm", flush=True)
        for w_idx in range(len(LAMBDA_WINDOWS)):
            seed = 10_000 + m_idx * 100 + w_idx
            tasks.append((sp, n_wat, eq_pos_all, bv, w_idx, seed))

    # Run 44 solvent windows across 5 worker processes (2 threads each -> 10 cores)
    solv_chunks: Dict[str, Dict[int, np.ndarray]] = {sp.name: {} for sp in specs}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for mol_name, win_idx, u_chunk in pool.map(_run_solvent_window_task, tasks):
            solv_chunks[mol_name][win_idx] = u_chunk

    # Solve MBAR for solvent and vacuum legs
    results_per_mol: Dict[str, Dict[str, Any]] = {}
    errors: List[float] = []
    k_solv = len(LAMBDA_WINDOWS)
    n_k_solv = [N_SNAPS] * k_solv

    for m_idx, sp in enumerate(specs):
        u_kn_solv = np.hstack([solv_chunks[sp.name][w] for w in range(k_solv)])
        mbar_solv = estimate_mbar(u_kn_solv, n_k_solv, beta=BETA)
        mbar_vac = run_vacuum_leg(sp, base_seed=50_000 + m_idx * 100)

        # ΔG_hyd = [F_solv(coupled) - F_solv(decoupled)] - [F_vac(coupled) - F_vac(decoupled)]
        # Since state 0 is coupled and state -1 is decoupled:
        # delta_F_0_to_last = F(decoupled) - F(coupled)
        dg_solv_kj = -mbar_solv["delta_F_0_to_last"]
        dg_vac_kj = -mbar_vac["delta_F_0_to_last"]
        dg_hyd_kcal = (dg_solv_kj - dg_vac_kj) / KJ_PER_KCAL
        se_kcal = math.sqrt(mbar_solv["se_0_to_last"] ** 2 + mbar_vac["se_0_to_last"] ** 2) / KJ_PER_KCAL
        err_kcal = dg_hyd_kcal - sp.dg_exp_kcal
        errors.append(err_kcal)

        o_mat = np.asarray(mbar_solv["overlap_matrix"], dtype=np.float64)
        min_adj_overlap = float(min(o_mat[k, k + 1] for k in range(k_solv - 1)))

        results_per_mol[sp.name] = {
            "formula": sp.formula,
            "n_waters": prep_boxes[sp.name][0],
            "total_charge_e": round(sum(sp.charges), 6),
            "dg_calc_kcal": round(dg_hyd_kcal, 4),
            "dg_exp_kcal": sp.dg_exp_kcal,
            "error_kcal": round(err_kcal, 4),
            "se_kcal": round(se_kcal, 4),
            "min_adjacent_overlap": round(min_adj_overlap, 4),
            "dg_solv_leg_kcal": round(dg_solv_kj / KJ_PER_KCAL, 4),
            "dg_vac_leg_kcal": round(dg_vac_kj / KJ_PER_KCAL, 4),
        }

    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    mae = sum(abs(e) for e in errors) / len(errors)
    elapsed = time.perf_counter() - t_start

    output = {
        "protocol": {
            "water_model": "amber14/tip3p.xml",
            "force_field": "OPLS-AA",
            "temperature_K": TEMPERATURE_K,
            "pressure_bar": PRESSURE_BAR,
            "rcut_nm": RCUT_NM,
            "timestep_ps": TIMESTEP_PS,
            "n_windows": k_solv,
            "equil_ps_per_window": EQUIL_STEPS * TIMESTEP_PS,
            "prod_ps_per_window": PROD_STEPS * TIMESTEP_PS,
            "snapshots_per_window": N_SNAPS,
            "platform": "CPU",
        },
        "molecules": results_per_mol,
        "rmse_kcal_mol": round(rmse, 4),
        "mae_kcal_mol": round(mae, 4),
        "runtime_seconds": round(elapsed, 2),
    }

    out_path = REPO_ROOT / "validation" / "freesolv_benchmark_results.json"
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
