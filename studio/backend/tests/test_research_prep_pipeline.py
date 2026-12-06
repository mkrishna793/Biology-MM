"""Phase 2 Gate: Automated PDBFixer -> OpenMM Modeller -> ParmEd AMBER Prep Pipeline."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

mm = pytest.importorskip("openmm")
pytest.importorskip("pdbfixer")
pytest.importorskip("parmed")

from biology_mm import prepare_biomolecular_system
from trium_studio.app import create_app
from trium_studio.authored_amber import AuthoredAmberModel


# Minimal 2-residue ALA-GLY dipeptide PDB (missing H atoms & terminal OXT -> repaired by PDBFixer)
_SAMPLE_PEPTIDE_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       1.251   2.392   0.000  1.00 20.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.216  1.00 20.00           C
ATOM      6  N   GLY A   2       3.329   1.531   0.000  1.00 20.00           N
ATOM      7  CA  GLY A   2       3.997   2.825   0.000  1.00 20.00           C
ATOM      8  C   GLY A   2       5.512   2.707   0.000  1.00 20.00           C
ATOM      9  O   GLY A   2       6.077   1.615   0.000  1.00 20.00           O
TER
END
"""


def test_prepare_biomolecular_system_repairs_solvates_and_runs():
    prep = prepare_biomolecular_system(
        _SAMPLE_PEPTIDE_PDB,
        ph=7.0,
        ionic_strength_molar=0.15,
        padding_nm=0.8,
        minimize=True,
    )
    meta = prep.metadata
    assert meta["certification_tier"] == "certified_production"
    assert meta["n_waters"] > 50
    assert meta["n_solute_atoms"] > 9  # hydrogens + OXT added by PDBFixer
    assert meta["n_atoms"] > meta["n_solute_atoms"] + 3 * meta["n_waters"] - 1

    model = AuthoredAmberModel.from_bytes(
        prep.prmtop_bytes,
        prep.inpcrd_bytes,
        platform="auto",
        constraints="hbonds",
        pressure_bar=1.0,
        barostat_interval=5,
    )
    try:
        pos, vel, box, pe, ke, frc = model.step_native(
            model.positions_nm,
            model.positions_nm * 0.0,
            n_steps=10,
            dt_ps=0.002,
            temperature_k=300.0,
            box_nm=model.box_nm,
        )
        assert pos.shape == (model.n_atoms, 3)
        assert box is not None
        assert pe < 0.0
    finally:
        model.close()


def test_prepare_amber_fastapi_endpoint_and_exports():
    app = create_app()
    client = TestClient(app)
    res = client.post(
        "/api/sessions/prepare-amber?filename=ala_gly.pdb&padding_nm=0.8&pressure_bar=1.0&dt=0.002",
        content=_SAMPLE_PEPTIDE_PDB.encode("utf-8"),
    )
    assert res.status_code == 200, res.text
    data = res.json()
    sid = data["session_id"]
    assert data["certification_tier"] == "certified_production"
    assert data["prep_report"]["n_waters"] > 50

    step = client.post(f"/api/sessions/{sid}/step", json={"n_steps": 10})
    assert step.status_code == 200, step.text
    m = step.json()
    assert m["health_status"] == "bounded"
    assert m["certification_tier"] == "certified_production"

    # Large-system-safe mmCIF + DCD exports
    assert client.get(f"/api/sessions/{sid}/structure.cif").status_code == 200
    assert client.get(f"/api/sessions/{sid}/export/dcd").status_code == 200
