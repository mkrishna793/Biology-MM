import math

import numpy as np
import openmm as mm
from openmm import unit
import pytest

from biology_mm import (
    BoreschAnchors,
    add_boresch_restraints,
    build_alchemical_abfe_system,
    build_hybrid_rbfe_system,
    map_ligands_mcs,
    parameterize_ligand_smiles,
    prepare_protein_ligand_complex,
    rocklin_charge_correction_kj_mol,
    run_rbfe_ddg_cycle,
    select_boresch_anchors,
    solve_perturbation_network_mle,
)


def test_parameterize_neutral_and_charged_ligands_with_openff_nagl():
    ethanol = parameterize_ligand_smiles("CCO", name="ETH", charge_method="auto", export_amber=True)
    benzene = parameterize_ligand_smiles("c1ccccc1", name="BNZ", charge_method="auto", export_amber=False)
    acetate = parameterize_ligand_smiles("CC(=O)[O-]", name="ACT", charge_method="auto", export_amber=True)

    assert ethanol.system.getNumParticles() == 9
    assert ethanol.positions_nm.shape == (9, 3)
    assert ethanol.net_charge_e == pytest.approx(0.0, abs=1e-4)
    assert "nagl" in ethanol.charge_method_used
    assert ethanol.prmtop_bytes and b"POINTERS" in ethanol.prmtop_bytes
    assert ethanol.inpcrd_bytes and len(ethanol.inpcrd_bytes) > 50

    assert benzene.system.getNumParticles() == 12
    assert benzene.net_charge_e == pytest.approx(0.0, abs=1e-4)
    assert benzene.prmtop_bytes is None

    assert acetate.system.getNumParticles() == 7
    assert acetate.net_charge_e == pytest.approx(-1.0, abs=1e-4)
    assert acetate.prmtop_bytes and len(acetate.prmtop_bytes) > 100


def test_map_ligands_mcs_ring_and_aliphatic():
    m_ring = map_ligands_mcs("c1ccccc1", "c1ccc(O)cc1")
    assert m_ring.num_core_atoms == 6
    assert len(m_ring.core_pairs) == 6
    assert len(m_ring.unique_a) == 0
    assert len(m_ring.unique_b) == 1

    m_alc = map_ligands_mcs("CO", "CCO")
    assert m_alc.num_core_atoms == 2
    assert len(m_alc.core_pairs) == 2
    assert len(m_alc.unique_a) == 0
    assert len(m_alc.unique_b) == 1


def test_boresch_anchor_selection_restraint_energy_and_analytical_release():
    # Construct non-collinear protein CA and ligand heavy-atom coordinates
    pos = np.array(
        [
            [0.00, 0.00, 0.00],   # 0: CA0
            [0.38, 0.05, 0.02],   # 1: CA1
            [0.62, 0.35, -0.05],  # 2: CA2
            [0.85, 0.15, 0.25],   # 3: CA3
            [1.15, 0.20, 0.05],   # 4: LIG0
            [1.28, 0.32, 0.08],   # 5: LIG1
            [1.25, 0.15, 0.22],   # 6: LIG2
            [1.40, 0.28, 0.20],   # 7: LIG3
        ],
        dtype=np.float64,
    )
    anchors = select_boresch_anchors(pos, [0, 1, 2, 3], [4, 5, 6, 7])
    assert isinstance(anchors, BoreschAnchors)
    assert math.sin(anchors.thetaA_rad) > 0.35
    assert math.sin(anchors.thetaB_rad) > 0.35
    assert anchors.r0_nm > 0.15

    sys = mm.System()
    for _ in range(8):
        sys.addParticle(12.0)
    info = add_boresch_restraints(sys, anchors, k_r=4184.0, k_theta=418.4, k_phi=418.4, temperature_K=300.0)
    assert info["delta_g_restrain_kj_mol"] > 0.0
    assert info["delta_g_release_kj_mol"] == pytest.approx(-info["delta_g_restrain_kj_mol"], rel=1e-12)

    integ = mm.VerletIntegrator(0.001)
    ctx = mm.Context(sys, integ, mm.Platform.getPlatformByName("Reference"))
    try:
        ctx.setPositions(pos * unit.nanometer)
        e_eq = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        assert e_eq == pytest.approx(0.0, abs=1e-7)

        # Displace ligand atoms along +X by 0.1 nm -> positive harmonic energy & restoring force
        pos_disp = pos.copy()
        pos_disp[4:] += np.array([0.1, 0.0, 0.0])
        ctx.setPositions(pos_disp * unit.nanometer)
        st_disp = ctx.getState(getEnergy=True, getForces=True)
        e_disp = st_disp.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        forces = st_disp.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        assert e_disp > 5.0
        assert np.linalg.norm(forces[anchors.ligand_anchors[0]]) > 10.0

        # Setting lambda_restraint = 0 disables restraint energy & forces completely
        ctx.setParameter("lambda_restraint", 0.0)
        st_off = ctx.getState(getEnergy=True, getForces=True)
        assert st_off.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(0.0, abs=1e-10)
    finally:
        del ctx
        del integ


def test_rocklin_charge_correction_neutral_and_q2_over_L_scaling():
    res0 = rocklin_charge_correction_kj_mol(0.0, 3.0)
    assert res0["delta_g_total_kj_mol"] == 0.0

    r_1_3 = rocklin_charge_correction_kj_mol(-1.0, 3.0)
    r_1_6 = rocklin_charge_correction_kj_mol(-1.0, 6.0)
    r_2_3 = rocklin_charge_correction_kj_mol(-2.0, 3.0)

    assert r_1_3["delta_g_net_kj_mol"] > 0.0
    assert r_1_3["delta_g_usv_kj_mol"] < 0.0
    assert r_1_3["delta_g_total_kj_mol"] > 0.0
    # Exact analytical scaling proportional to q^2 / L
    assert r_1_6["delta_g_total_kj_mol"] == pytest.approx(0.5 * r_1_3["delta_g_total_kj_mol"], rel=1e-12)
    assert r_2_3["delta_g_total_kj_mol"] == pytest.approx(4.0 * r_1_3["delta_g_total_kj_mol"], rel=1e-12)

    # With RIP supplied, DSC term is non-zero
    r_rip = rocklin_charge_correction_kj_mol(-1.0, 3.0, rip_kj_mol_nm3=20.0)
    assert r_rip["delta_g_dsc_kj_mol"] != 0.0


def test_solve_perturbation_network_mle_consistent_and_inconsistent_cycle():
    # Consistent triangle: G_A=0, G_B=-4.0, G_C=-1.5 (mean-zero: +1.8333, -2.1667, +0.3333)
    consistent_edges = [
        ("A", "B", -4.0, 0.2),
        ("B", "C", 2.5, 0.2),
        ("A", "C", -1.5, 0.2),
    ]
    res_ok = solve_perturbation_network_mle(consistent_edges)
    assert res_ok["cycle_closure_rmse_kj_mol"] == pytest.approx(0.0, abs=1e-10)
    dg = res_ok["delta_g_kj_mol"]
    assert dg["B"] - dg["A"] == pytest.approx(-4.0, abs=1e-10)
    assert dg["C"] - dg["B"] == pytest.approx(2.5, abs=1e-10)
    assert dg["C"] - dg["A"] == pytest.approx(-1.5, abs=1e-10)

    # Inconsistent cycle with 1.5 kJ/mol closure error
    inconsistent_edges = [
        ("A", "B", -4.0, 0.2),
        ("B", "C", 2.5, 0.2),
        ("A", "C", 0.0, 0.2),
    ]
    res_bad = solve_perturbation_network_mle(inconsistent_edges)
    assert res_bad["cycle_closure_rmse_kj_mol"] == pytest.approx(0.5, abs=1e-10)
    assert max(abs(r) for r in res_bad["edge_residuals_kj_mol"]) == pytest.approx(0.5, abs=1e-10)


def test_complex_prep_and_abfe_alchemical_energy_consistency():
    pdb_str = (
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C\n"
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O\n"
        "ATOM      5  CB  ALA A   1       1.986  -0.760  -1.220  1.00  0.00           C\n"
        "ATOM      6  N   GLY A   2       3.319   1.520   0.000  1.00  0.00           N\n"
        "ATOM      7  CA  GLY A   2       3.960   2.820   0.000  1.00  0.00           C\n"
        "ATOM      8  C   GLY A   2       5.470   2.750   0.000  1.00  0.00           C\n"
        "ATOM      9  O   GLY A   2       6.050   1.670   0.000  1.00  0.00           O\n"
        "END\n"
    )
    cpx = prepare_protein_ligand_complex(
        pdb_str,
        "CCO",
        padding_nm=0.7,
        ionic_strength_molar=0.1,
        minimize=True,
        max_minimize_iters=50,
    )
    assert len(cpx.protein_indices) > 10
    assert len(cpx.ligand_indices) == 9
    assert len(cpx.solvent_indices) > 30
    assert cpx.net_charge_e == pytest.approx(0.0, abs=1e-3)

    alc_sys, _ = build_alchemical_abfe_system(cpx.system, cpx.ligand_indices, cutoff_nm=cpx.metadata["cutoff_nm"])

    def _eval_energy(sys_obj, set_lam=False):
        integ = mm.VerletIntegrator(0.001)
        ctx = mm.Context(sys_obj, integ, mm.Platform.getPlatformByName("Reference"))
        try:
            ctx.setPositions(cpx.positions_nm * unit.nanometer)
            if set_lam:
                ctx.setParameter("lambda_elec", 1.0)
                ctx.setParameter("lambda_sterics", 1.0)
            e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            if set_lam:
                ctx.setParameter("lambda_elec", 0.0)
                ctx.setParameter("lambda_sterics", 0.0)
                e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                return e1, e0
            return e1
        finally:
            del ctx
            del integ

    e_ref = _eval_energy(cpx.system, set_lam=False)
    e_lam1, e_lam0 = _eval_energy(alc_sys, set_lam=True)
    # Coupled alchemical energy at lambda=(1,1) matches unmodified system closely
    assert e_lam1 == pytest.approx(e_ref, abs=1.0)
    assert math.isfinite(e_lam0)


def test_explicit_tip3p_rbfe_hrex_mbar_methanol_to_ethanol():
    lig_a = parameterize_ligand_smiles("CO", name="MET", charge_method="auto", export_amber=False)
    lig_b = parameterize_ligand_smiles("CCO", name="ETH", charge_method="auto", export_amber=False)
    mapping = map_ligands_mcs("CO", "CCO")

    hyb_sys, hyb_info = build_hybrid_rbfe_system(
        lig_a, lig_b, mapping, solvent_box_nm=(2.2, 2.2, 2.2), cutoff_nm=0.85
    )
    assert hyb_info["n_hybrid_atoms"] > 6
    assert hyb_info["n_total_atoms"] > 200

    res = run_rbfe_ddg_cycle(
        lig_a,
        lig_b,
        mapping,
        solvent_box_nm=(2.2, 2.2, 2.2),
        lambda_schedule=[
            (0.0, 0.0),
            (0.25, 0.25),
            (0.5, 0.5),
            (0.75, 0.75),
            (1.0, 1.0),
        ],
        n_iterations=8,
        steps_per_iteration=30,
        equilibration_iterations=2,
        cutoff_nm=0.85,
    )
    assert math.isfinite(res["ddg_kj_mol"])
    assert math.isfinite(res["se_kj_mol"]) and res["se_kj_mol"] >= 0.0
    assert res["min_adjacent_overlap"] > 0.03
    assert res["overlap_healthy"] is True
    assert 0.0 <= res["solvent_leg"]["acceptance_rate"] <= 1.0
