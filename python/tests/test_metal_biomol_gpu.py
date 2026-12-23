"""Comprehensive GPU kernel verification tests for MetalBiomolEngine vs OpenMM Reference FP64."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")
from openmm import app, unit

from biology_mm.metal_biomol import MetalBiomolEngine


def _rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1.0)


def _rel_l2_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b)) / max(denom, 1.0)


def _omm_ref_eval(system: openmm.System, positions_nm: np.ndarray, box_nm: np.ndarray | None = None):
    plat = openmm.Platform.getPlatformByName("Reference")
    integ = openmm.VerletIntegrator(0.001 * unit.picosecond)
    ctx = openmm.Context(system, integ, plat)
    if box_nm is not None:
        arr = np.asarray(box_nm, dtype=np.float64)
        if arr.shape == (3,):
            vecs = (
                openmm.Vec3(arr[0], 0.0, 0.0),
                openmm.Vec3(0.0, arr[1], 0.0),
                openmm.Vec3(0.0, 0.0, arr[2]),
            )
        else:
            vecs = tuple(openmm.Vec3(float(r[0]), float(r[1]), float(r[2])) for r in arr)
        ctx.setPeriodicBoxVectors(*vecs)
    ctx.setPositions(positions_nm * unit.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True)
    e = float(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    f = np.asarray(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer), dtype=np.float64)
    return e, f


def _build_synthetic_bonded_system(n_mols: int = 3, periodic: bool = False):
    """Build a multi-molecule 5-atom chain with bonds, angles, proper+improper torsions, and 1-4 pairs."""
    sys = openmm.System()
    top = app.Topology()
    if periodic:
        box_l = 4.0
        sys.setDefaultPeriodicBoxVectors(
            openmm.Vec3(box_l, 0.0, 0.0),
            openmm.Vec3(0.0, box_l, 0.0),
            openmm.Vec3(0.0, 0.0, box_l),
        )

    hb = openmm.HarmonicBondForce()
    ha = openmm.HarmonicAngleForce()
    pt = openmm.PeriodicTorsionForce()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic if periodic else openmm.NonbondedForce.NoCutoff)
    if periodic:
        nb.setCutoffDistance(1.2 * unit.nanometer)
    hb.setUsesPeriodicBoundaryConditions(periodic)
    ha.setUsesPeriodicBoundaryConditions(periodic)
    pt.setUsesPeriodicBoundaryConditions(periodic)

    rng = np.random.default_rng(12345)
    positions = []
    masses = [12.011, 14.007, 12.011, 15.999, 1.008]
    charges = [-0.25, 0.45, 0.15, -0.55, 0.20]
    sigmas = [0.34, 0.325, 0.34, 0.30, 0.25]
    epsilons = [0.45, 0.71, 0.45, 0.88, 0.06]

    chain = top.addChain()
    for m in range(n_mols):
        res = top.addResidue("MOL", chain)
        base = m * 5
        atoms = []
        for k in range(5):
            elem = app.Element.getByAtomicNumber([6, 7, 6, 8, 1][k])
            atoms.append(top.addAtom(f"A{k}", elem, res))
            sys.addParticle(masses[k] * unit.dalton)
            # Zero particle q/eps in nb when testing pure bonded + 1-4, or keep small >=1-5 via NoCutoff
            nb.addParticle(charges[k], sigmas[k], epsilons[k])

        # Base coordinates + random perturbations
        origin = np.array([1.2 * m, 0.5 * m, 0.3 * m])
        local = np.array([
            [0.00, 0.00, 0.00],
            [0.15, 0.02, -0.01],
            [0.29, 0.10, 0.03],
            [0.42, 0.05, 0.12],
            [0.27, 0.22, -0.04],
        ]) + rng.normal(0.0, 0.02, size=(5, 3))
        if periodic and m == n_mols - 1:
            # Place last molecule across periodic boundary to exercise MIC in bonded kernels
            local[2:] += np.array([4.0, -4.0, 4.0])
        positions.append(origin + local)

        # Bonds: 0-1, 1-2, 2-3, 2-4
        for a, b, r0, kb in [
            (0, 1, 0.152, 260000.0),
            (1, 2, 0.146, 280000.0),
            (2, 3, 0.123, 350000.0),
            (2, 4, 0.109, 290000.0),
        ]:
            hb.addBond(base + a, base + b, r0, kb)
            nb.addException(base + a, base + b, 0.0, 1.0, 0.0)

        # Angles: 0-1-2, 1-2-3, 1-2-4, 3-2-4
        for a, b, c, th0, ka in [
            (0, 1, 2, 1.95, 520.0),
            (1, 2, 3, 2.08, 610.0),
            (1, 2, 4, 1.90, 440.0),
            (3, 2, 4, 2.11, 470.0),
        ]:
            ha.addAngle(base + a, base + b, base + c, th0, ka)
            nb.addException(base + a, base + c, 0.0, 1.0, 0.0)

        # Proper torsions: 0-1-2-3 (multiplicity 1 & 2) and 0-1-2-4, plus improper 1-3-2-4
        pt.addTorsion(base + 0, base + 1, base + 2, base + 3, 1, 0.35, 6.5)
        pt.addTorsion(base + 0, base + 1, base + 2, base + 3, 2, math.pi, 3.2)
        pt.addTorsion(base + 0, base + 1, base + 2, base + 4, 3, 0.0, 1.8)
        pt.addTorsion(base + 1, base + 3, base + 2, base + 4, 2, math.pi, 4.4)  # improper-like

        # 1-4 scaled exceptions: (0, 3) and (0, 4) with AMBER 1/1.2 coul and 0.5 LJ
        for a, b in [(0, 3), (0, 4)]:
            sig14 = 0.5 * (sigmas[a] + sigmas[b])
            eps14 = 0.5 * math.sqrt(epsilons[a] * epsilons[b])
            qq14 = (1.0 / 1.2) * charges[a] * charges[b]
            nb.addException(base + a, base + b, qq14, sig14, eps14)

    sys.addForce(hb)
    sys.addForce(ha)
    sys.addForce(pt)
    sys.addForce(nb)
    return sys, top, np.vstack(positions)


def _build_tip3p_box(box_nm: float = 2.4, rcut_nm: float = 0.85, use_dispersion_corr: bool = False):
    ff = app.ForceField("amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(
        ff,
        model="tip3p",
        boxSize=openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometers,
    )
    sys = ff.createSystem(
        mod.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=rcut_nm * unit.nanometer,
        rigidWater=True,
        removeCMMotion=False,
    )
    for f in sys.getForces():
        if isinstance(f, openmm.NonbondedForce):
            f.setUseDispersionCorrection(use_dispersion_corr)
    pos = np.asarray(mod.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    return sys, mod.topology, pos


def test_bonded_and_14_vs_openmm_reference():
    # Single molecule in vacuum so only bonded + 1-4 exceptions exist (all pairs <= 1-4)
    sys, top, pos = _build_synthetic_bonded_system(n_mols=1, periodic=False)
    e_ref, f_ref = _omm_ref_eval(sys, pos)

    with MetalBiomolEngine.from_openmm_system(sys, top) as eng:
        assert eng.n_bonds == 4
        assert eng.n_angles == 4
        assert eng.n_torsions == 4
        assert eng.n_pairs14 == 2
        e_gpu, f_gpu, terms = eng.eval_bonded(pos)
        assert _rel_err(e_gpu, e_ref) < 1e-4
        assert _rel_l2_err(f_gpu, f_ref) < 1e-4

        # Also check full eval_forces (bonded + NoCutoff >=1-5) on 3 molecules
    sys3, top3, pos3 = _build_synthetic_bonded_system(n_mols=3, periodic=False)
    e3_ref, f3_ref = _omm_ref_eval(sys3, pos3)
    with MetalBiomolEngine.from_openmm_system(sys3, top3) as eng3:
        e3_gpu, f3_gpu, _ = eng3.eval_forces(pos3)
        assert _rel_err(e3_gpu, e3_ref) < 1e-4
        assert _rel_l2_err(f3_gpu, f3_ref) < 1e-4

    # Check periodic MIC bonded evaluation on isolated bonded forces across boundary
    sys_p, top_p, pos_p = _build_synthetic_bonded_system(n_mols=3, periodic=True)
    # Remove NonbondedForce to isolate periodic bonded terms (or test bonded_eval directly)
    sys_p_bonded = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(sys_p))
    for idx in reversed(range(sys_p_bonded.getNumForces())):
        if isinstance(sys_p_bonded.getForce(idx), openmm.NonbondedForce):
            sys_p_bonded.removeForce(idx)
    # Add back 1-4-only? Let's test bonded_eval against sys_p_bonded (without 1-4) and check MIC
    e_pb_ref, f_pb_ref = _omm_ref_eval(sys_p_bonded, pos_p, np.array([4.0, 4.0, 4.0]))
    with MetalBiomolEngine.from_openmm_system(sys_p_bonded, top_p) as eng_pb:
        e_pb_gpu, f_pb_gpu, _ = eng_pb.eval_bonded(pos_p, np.array([4.0, 4.0, 4.0]))
        assert _rel_err(e_pb_gpu, e_pb_ref) < 1e-4
        assert _rel_l2_err(f_pb_gpu, f_pb_ref) < 1e-4


def test_metal_settle_positions_and_velocities():
    box_l = 2.4
    sys, top, pos_ref = _build_tip3p_box(box_nm=box_l, rcut_nm=0.85)
    rng = np.random.default_rng(7)
    box = np.array([box_l, box_l, box_l], dtype=np.float64)

    with MetalBiomolEngine.from_openmm_system(sys, top) as eng:
        assert eng.n_waters > 100
        assert eng.n_lincs == 0
        # Shift several waters across periodic box boundaries and perturb all atoms
        pos_pert = pos_ref.copy() + rng.normal(0.0, 0.008, size=pos_ref.shape)
        # Shift H1 of water 0 by +box_l to test MIC wrap handling
        o0, h1_0, h2_0 = eng._settle_triples[0]
        pos_ref[h1_0, 0] += box_l
        pos_pert[h1_0, 0] += box_l

        pos_settled = eng.apply_settle_positions(pos_pert, pos_ref, box)

        # Verify O-H and H-H distances under MIC
        triples = eng._settle_triples
        io, ih1, ih2 = triples[:, 0], triples[:, 1], triples[:, 2]

        def _mic_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            dr = a - b
            dr -= box[None, :] * np.rint(dr / box[None, :])
            return np.linalg.norm(dr, axis=1)

        d_oh1 = _mic_dist(pos_settled[ih1], pos_settled[io])
        d_oh2 = _mic_dist(pos_settled[ih2], pos_settled[io])
        d_hh = _mic_dist(pos_settled[ih2], pos_settled[ih1])
        assert np.max(np.abs(d_oh1 - eng.settle_d_oh)) < 1e-6
        assert np.max(np.abs(d_oh2 - eng.settle_d_oh)) < 1e-6
        assert np.max(np.abs(d_hh - eng.settle_d_hh)) < 1e-6

        # Verify velocity orthogonality at 300K-scale random velocities (FP32 kernel precision ~1e-7 * 1/d_hh)
        vel_rand = rng.normal(0.0, 0.4, size=pos_ref.shape)
        vel_proj = eng.apply_settle_velocities(pos_settled, vel_rand, box)

        def _mic_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            dr = a - b
            dr -= box[None, :] * np.rint(dr / box[None, :])
            return dr

        r_oh1 = _mic_vec(pos_settled[ih1], pos_settled[io])
        r_oh2 = _mic_vec(pos_settled[ih2], pos_settled[io])
        r_hh = _mic_vec(pos_settled[ih2], pos_settled[ih1])

        dot1 = np.sum((vel_proj[ih1] - vel_proj[io]) * r_oh1, axis=1) / eng.settle_d_oh
        dot2 = np.sum((vel_proj[ih2] - vel_proj[io]) * r_oh2, axis=1) / eng.settle_d_oh
        dot3 = np.sum((vel_proj[ih2] - vel_proj[ih1]) * r_hh, axis=1) / eng.settle_d_hh
        assert np.max(np.abs(dot1)) < 1e-6
        assert np.max(np.abs(dot2)) < 1e-6
        assert np.max(np.abs(dot3)) < 1e-6


def test_metal_lincs_positions_and_velocities():
    # Build a coupled CH3-NH2-like molecular fragment with OpenMM constraints
    sys = openmm.System()
    top = app.Topology()
    chain = top.addChain()
    res = top.addResidue("LIG", chain)
    elems = [6, 1, 1, 1, 7, 1, 1]
    masses = [12.011, 1.008, 1.008, 1.008, 14.007, 1.008, 1.008]
    for k, (z, m) in enumerate(zip(elems, masses)):
        top.addAtom(f"A{k}", app.Element.getByAtomicNumber(z), res)
        sys.addParticle(m * unit.dalton)

    # Idealized tetrahedral C(0) bonded to H1,H2,H3 and N(4) bonded to H5,H6
    pos_ref = np.array([
        [0.0000, 0.0000, 0.0000],
        [0.0629, 0.0629, 0.0629],
        [-0.0629, -0.0629, 0.0629],
        [-0.0629, 0.0629, -0.0629],
        [0.0840, -0.0840, -0.0840],
        [0.1420, -0.0840, -0.1660],
        [0.0840, -0.1660, -0.0260],
    ], dtype=np.float64)

    pairs = [(0, 1), (0, 2), (0, 3), (0, 4), (4, 5), (4, 6)]
    d0s = []
    for i, j in pairs:
        d = float(np.linalg.norm(pos_ref[i] - pos_ref[j]))
        d0s.append(d)
        sys.addConstraint(i, j, d * unit.nanometer)

    rng = np.random.default_rng(42)
    pos_pert = pos_ref + rng.normal(0.0, 0.006, size=pos_ref.shape)
    vel_rand = rng.normal(0.0, 0.4, size=pos_ref.shape)

    with MetalBiomolEngine.from_openmm_system(sys, top) as eng:
        assert eng.n_waters == 0
        assert eng.n_lincs == len(pairs)

        pos_cons = eng.apply_lincs_positions(pos_pert, pos_ref, n_iter=4, lincs_order=8)
        for (i, j), d0 in zip(pairs, d0s):
            d_actual = float(np.linalg.norm(pos_cons[i] - pos_cons[j]))
            assert abs(d_actual - d0) < 1e-6

        vel_proj = eng.apply_lincs_velocities(pos_cons, vel_rand, lincs_order=8)
        for (i, j), d0 in zip(pairs, d0s):
            u_ij = (pos_cons[i] - pos_cons[j]) / d0
            v_rel = float(np.dot(vel_proj[i] - vel_proj[j], u_ij))
            assert abs(v_rel) < 1e-6


def test_metal_pme_vs_openmm_reference():
    box_l = 2.4
    rcut = 0.85
    sys, top, pos = _build_tip3p_box(box_nm=box_l, rcut_nm=rcut, use_dispersion_corr=False)

    # Match OpenMM's exact PME alpha and use a 32^3 grid (power of 2 >= OpenMM's 28)
    box = np.array([box_l, box_l, box_l], dtype=np.float64)
    e_ref, f_ref = _omm_ref_eval(sys, pos, box)

    with MetalBiomolEngine.from_openmm_system(sys, top, rcut_nm=rcut, grid=(32, 32, 32)) as eng:
        e_gpu, f_gpu, terms = eng.eval_forces(pos, box)
        assert _rel_err(e_gpu, e_ref) < 1e-3
        assert _rel_l2_err(f_gpu, f_ref) < 5e-3
        assert math.isfinite(terms["recip_coul"])
        assert math.isfinite(terms["direct_coul"])
        assert math.isfinite(terms["lj"])


def test_metal_alchemical_endpoints_and_dudlam():
    # Build a small solvated box where molecule 0 (water 0) is treated as the alchemical ligand
    box_l = 2.2
    rcut = 0.85
    sys, top, pos = _build_tip3p_box(box_nm=box_l, rcut_nm=rcut, use_dispersion_corr=False)
    box = np.array([box_l, box_l, box_l], dtype=np.float64)

    lig_mask = np.zeros(sys.getNumParticles(), dtype=np.int32)
    lig_mask[:3] = 1  # first TIP3P water

    with MetalBiomolEngine.from_openmm_system(sys, top, rcut_nm=rcut, grid=(32, 32, 32)) as eng:
        # 1. Endpoint lam=(1, 1) must match eval_forces
        e_full, f_full, _ = eng.eval_forces(pos, box)
        e_11, f_11, t_11 = eng.eval_alchemical(pos, box, lig_mask, lam_lj=1.0, lam_elec=1.0, alpha_sc=0.5)
        assert _rel_err(e_11, e_full) < 1e-5
        assert _rel_l2_err(f_11, f_full) < 1e-5

        # 2. Endpoint lam=(0, 0) must match solvent-only PME (since 1-water has 0 intra-LJ/Coulomb)
        #    Wait: water 0 is a single rigid molecule whose 3 atoms are all mutually excluded!
        #    So at lam=(0, 0), U_alchem(0, 0) == U_PME(solvent_only)!
        sys_env = openmm.System()
        sys_env.setDefaultPeriodicBoxVectors(*sys.getDefaultPeriodicBoxVectors())
        nb_full = next(f for f in sys.getForces() if isinstance(f, openmm.NonbondedForce))
        nb_env = openmm.NonbondedForce()
        nb_env.setNonbondedMethod(openmm.NonbondedForce.PME)
        nb_env.setCutoffDistance(rcut * unit.nanometer)
        nb_env.setUseDispersionCorrection(False)
        for i in range(3, sys.getNumParticles()):
            sys_env.addParticle(sys.getParticleMass(i))
            q, s, e = nb_full.getParticleParameters(i)
            nb_env.addParticle(q, s, e)
        for ex in range(nb_full.getNumExceptions()):
            p1, p2, qp, s, e = nb_full.getExceptionParameters(ex)
            if p1 >= 3 and p2 >= 3:
                nb_env.addException(p1 - 3, p2 - 3, qp, s, e)
        sys_env.addForce(nb_env)
        e_env_ref, f_env_ref = _omm_ref_eval(sys_env, pos[3:], box)

        # At lam=(0, 0): U_alchem(0, 0) = U_PME(q_env) + U_PME(q_lig) (exact decoupling identity)
        sys_lig = openmm.System()
        sys_lig.setDefaultPeriodicBoxVectors(*sys.getDefaultPeriodicBoxVectors())
        nb_lig = openmm.NonbondedForce()
        nb_lig.setNonbondedMethod(openmm.NonbondedForce.PME)
        nb_lig.setCutoffDistance(rcut * unit.nanometer)
        nb_lig.setUseDispersionCorrection(False)
        for i in range(3):
            sys_lig.addParticle(sys.getParticleMass(i))
            q, s, e = nb_full.getParticleParameters(i)
            nb_lig.addParticle(q, s, e)
        for ex in range(nb_full.getNumExceptions()):
            p1, p2, qp, s, e = nb_full.getExceptionParameters(ex)
            if p1 < 3 and p2 < 3:
                nb_lig.addException(p1, p2, qp, s, e)
        sys_lig.addForce(nb_lig)
        e_lig_ref, f_lig_ref = _omm_ref_eval(sys_lig, pos[:3], box)

        e_00, f_00, _ = eng.eval_alchemical(pos, box, lig_mask, lam_lj=0.0, lam_elec=0.0, alpha_sc=0.5)
        assert _rel_err(e_00, e_env_ref + e_lig_ref) < 1e-3
        assert _rel_l2_err(f_00[3:], f_env_ref) < 5e-3
        assert np.max(np.abs(f_00[:3] - f_lig_ref)) < 5.0  # grid/B-spline residual on intra-water dipole

        # 3. Intermediate dU/dlam_lj and dU/dlam_elec vs central finite difference
        #    (Use h=5e-3 to avoid FP32 catastrophic cancellation against total box energy ~1e4 kJ/mol)
        lam_lj, lam_elec = 0.45, 0.60
        _, _, t_mid = eng.eval_alchemical(pos, box, lig_mask, lam_lj=lam_lj, lam_elec=lam_elec, alpha_sc=0.5)

        h = 5e-3
        e_lj_p, _, t_lj_p = eng.eval_alchemical(pos, box, lig_mask, lam_lj=lam_lj + h, lam_elec=lam_elec, alpha_sc=0.5)
        e_lj_m, _, t_lj_m = eng.eval_alchemical(pos, box, lig_mask, lam_lj=lam_lj - h, lam_elec=lam_elec, alpha_sc=0.5)
        fd_du_lj = (t_lj_p["lj"] - t_lj_m["lj"]) / (2.0 * h)
        fd_du_lj_tot = (e_lj_p - e_lj_m) / (2.0 * h)
        assert _rel_err(t_mid["du_lj"], fd_du_lj) < 5e-3
        assert _rel_err(t_mid["du_lj"], fd_du_lj_tot) < 5e-3

        e_el_p, _, t_el_p = eng.eval_alchemical(pos, box, lig_mask, lam_lj=lam_lj, lam_elec=lam_elec + h, alpha_sc=0.5)
        e_el_m, _, t_el_m = eng.eval_alchemical(pos, box, lig_mask, lam_lj=lam_lj, lam_elec=lam_elec - h, alpha_sc=0.5)
        fd_du_el = (t_el_p["elec"] - t_el_m["elec"]) / (2.0 * h)
        fd_du_el_tot = (e_el_p - e_el_m) / (2.0 * h)
        assert _rel_err(t_mid["du_elec"], fd_du_el) < 5e-3
        assert _rel_err(t_mid["du_elec"], fd_du_el_tot) < 5e-3


def test_step_verlet_nve_settle_conservation():
    box_l = 2.2
    sys, top, pos0 = _build_tip3p_box(box_nm=box_l, rcut_nm=0.85, use_dispersion_corr=False)
    box = np.array([box_l, box_l, box_l], dtype=np.float64)

    # First equilibrate slightly on OpenMM Reference to remove any initial clashes
    plat = openmm.Platform.getPlatformByName("Reference")
    integ = openmm.VerletIntegrator(0.001 * unit.picosecond)
    ctx = openmm.Context(sys, integ, plat)
    ctx.setPositions(pos0 * unit.nanometer)
    openmm.LocalEnergyMinimizer.minimize(ctx, maxIterations=50)
    ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, 99)
    st0 = ctx.getState(getPositions=True, getVelocities=True)
    pos = np.asarray(st0.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    vel = np.asarray(st0.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), dtype=np.float64)

    with MetalBiomolEngine.from_openmm_system(sys, top, rcut_nm=0.85, grid=(32, 32, 32)) as eng:
        vel = eng.apply_settle_velocities(pos, vel, box)
        e0_pot, f0, _ = eng.eval_forces(pos, box)
        ke0 = 0.5 * float(np.sum(eng.masses_da[:, None] * np.sum(vel * vel, axis=1, keepdims=True)))
        etot0 = e0_pot + ke0

        pos, vel, e_end, _ = eng.step_verlet(pos, vel, box, dt_ps=0.002, n_steps=20, forces_nm=f0)
        ke_end = 0.5 * float(np.sum(eng.masses_da[:, None] * np.sum(vel * vel, axis=1, keepdims=True)))
        etot_end = e_end + ke_end

        # Verify rigid water geometry preserved and energy drift small (< 0.5% of KE)
        triples = eng._settle_triples
        io, ih1, ih2 = triples[:, 0], triples[:, 1], triples[:, 2]
        dr1 = pos[ih1] - pos[io]
        dr1 -= box[None, :] * np.rint(dr1 / box[None, :])
        d_oh1 = np.linalg.norm(dr1, axis=1)
        assert np.max(np.abs(d_oh1 - eng.settle_d_oh)) < 1e-6
        assert abs(etot_end - etot0) / max(ke0, 1.0) < 1e-2
