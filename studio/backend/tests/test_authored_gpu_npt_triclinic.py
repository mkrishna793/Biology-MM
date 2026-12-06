"""Phase 1 Gate: OpenMM GPU/CPU platform parity, triclinic PME, HBonds+HMR, and NPT barostat."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
parmed = pytest.importorskip("parmed")
from openmm import app, unit as u

from biology_mm import AtomicSystem
from trium_studio.authored_amber import AuthoredAmberModel
from trium_studio.engine_core import SimulationSession
from trium_studio.tryte_tiles import TryteTileFullAtomSession


def _build_solvated_water_amber_pair(*, triclinic: bool = False):
    modeller = app.Modeller(app.Topology(), [])
    ff = app.ForceField("amber14/tip3p.xml")
    if triclinic:
        vecs = (
            mm.Vec3(2.2, 0.0, 0.0),
            mm.Vec3(0.35, 2.2, 0.0),
            mm.Vec3(0.15, 0.15, 2.2),
        ) * u.nanometer
        modeller.addSolvent(ff, model="tip3p", boxVectors=vecs)
    else:
        modeller.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(2.2, 2.2, 2.2) * u.nanometer)
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * u.nanometer,
        constraints=None,
        rigidWater=False,
    )
    struct = parmed.openmm.load_topology(modeller.topology, system, xyz=modeller.positions)
    with TemporaryDirectory(prefix="phase1-amber-") as tmp:
        p_path = Path(tmp) / "water.prmtop"
        r_path = Path(tmp) / "water.rst7"
        struct.save(str(p_path), format="amber", overwrite=True)
        struct.save(str(r_path), format="rst7", overwrite=True)
        return p_path.read_bytes(), r_path.read_bytes(), modeller.topology.getNumAtoms()


def test_authored_gpu_or_cpu_parity_with_reference():
    prmtop, inpcrd, n_atoms = _build_solvated_water_amber_pair(triclinic=False)
    ref = AuthoredAmberModel.from_bytes(prmtop, inpcrd, platform="Reference")
    auto = AuthoredAmberModel.from_bytes(prmtop, inpcrd, platform="auto")
    try:
        assert auto.certification_tier == "certified_production"
        assert auto.platform_name in ("CUDA", "OpenCL", "CPU", "Reference")
        e_ref, f_ref = ref.evaluate(ref.positions_nm)
        e_auto, f_auto = auto.evaluate(auto.positions_nm)
        rel_e = abs(e_auto - e_ref) / max(abs(e_ref), 1.0)
        rel_f = float(np.max(np.abs(f_auto - f_ref))) / max(float(np.max(np.abs(f_ref))), 1.0)
        assert rel_e < 1e-4, f"Energy parity error {rel_e} on {auto.platform_name}"
        assert rel_f < 1e-4, f"Force parity error {rel_f} on {auto.platform_name}"
    finally:
        ref.close()
        auto.close()


def test_authored_triclinic_pme_and_certification_tiers():
    prmtop, inpcrd, n_atoms = _build_solvated_water_amber_pair(triclinic=True)
    model = AuthoredAmberModel.from_bytes(prmtop, inpcrd, platform="auto")
    try:
        assert model.box_nm is not None
        assert abs(model.box_nm[1, 0]) > 0.1 or abs(model.box_nm[0, 1]) > 0.1
        sys = AtomicSystem(
            positions=model.positions_nm.copy(),
            masses=model.masses_dalton.copy(),
            charges=np.zeros(n_atoms),
            names=["O", "H", "H"] * (n_atoms // 3),
            box_lengths=tuple(float(x) for x in np.diag(model.box_nm)),
            units="md",
        )
        sess = SimulationSession(sys, mode="authored_amber", dt=0.0005, temperature=300.0, authored_model=model)
        m = sess.get_metrics()
        assert m["certification_tier"] == "certified_production"
        assert m["force_model"]["certification_tier"] == "certified_production"
    finally:
        model.close()

    tryte = TryteTileFullAtomSession(
        positions_nm=np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]], dtype=np.float32),
        atomic_numbers=["C", "C"],
        bonds=[(0, 1)],
    )
    assert tryte.get_metrics()["certification_tier"] == "exploratory_interactive"


def test_authored_hbonds_hmr_4fs_and_npt_barostat():
    prmtop, inpcrd, n_atoms = _build_solvated_water_amber_pair(triclinic=False)
    model = AuthoredAmberModel.from_bytes(
        prmtop,
        inpcrd,
        platform="auto",
        constraints="hbonds",
        hydrogen_mass_amu=3.0,
        pressure_bar=1.0,
        barostat_interval=5,
        temperature_k=300.0,
    )
    try:
        sys = AtomicSystem(
            positions=model.positions_nm.copy(),
            masses=model.masses_dalton.copy(),
            charges=np.zeros(n_atoms),
            names=["O", "H", "H"] * (n_atoms // 3),
            box_lengths=tuple(float(x) for x in np.diag(model.box_nm)),
            units="md",
        )
        sess = SimulationSession(sys, mode="authored_amber", dt=0.004, temperature=300.0, authored_model=model)
        sess.minimize_authored(tolerance_kj_mol_nm=10.0, max_iterations=200)
        vol0 = sess.get_metrics()["volume_nm3"]
        m = sess.step(50)
        assert m["health_status"] == "bounded"
        assert np.isfinite(m["potential_energy"]) and np.isfinite(m["temperature_K"])
        assert m["force_model"]["constraints"] == "hbonds"
        assert m["force_model"]["pressure_bar"] == 1.0
        assert abs(m["volume_nm3"] - vol0) > 1e-6
    finally:
        model.close()
