import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from biology_mm.trajectory_io import read_dcd
from trium_studio.app import create_app


@pytest.mark.parametrize("storage_mode", ["float64-full", "full"])
def test_uploaded_water_pdb_export_preserves_atom_identity_and_bonds(storage_mode):
    source = (
        "CRYST1   32.000   34.000   36.000  90.00  90.00  90.00 P 1           1\n"
        "HETATM    1  OA  LIG B   8       4.000   5.000   6.000  1.00  0.00           O\n"
        "HETATM    2  HB  LIG B   8       4.960   5.000   6.000  1.00  0.00           H\n"
        "HETATM    3  HC  LIG B   8       3.760   5.920   6.000  1.00  0.00           H\n"
        "CONECT    1    2    3\nEND\n"
    )
    with TestClient(create_app()) as client:
        result = client.post(f"/api/sessions/upload?filename=ligand.pdb&storage_mode={storage_mode}", content=source.encode())
        assert result.status_code == 200, result.text
        sid = result.json()["session_id"]
        result = client.get(f"/api/sessions/{sid}/export/pdb")
        assert result.status_code == 200, result.text
        dcd_result = client.get(f"/api/sessions/{sid}/export/dcd")
        assert dcd_result.status_code == 200, dcd_result.text

    output = result.text
    records = [line for line in output.splitlines() if line.startswith(("ATOM  ", "HETATM"))]
    assert sorted(line[12:16].strip() for line in records) == ["HB", "HC", "OA"]
    assert [line[17:26] for line in records] == ["LIG B   8"] * 3
    assert {line[12:16].strip(): line[76:78].strip() for line in records} == {"OA": "O", "HB": "H", "HC": "H"}
    assert any(line.startswith("CONECT") for line in output.splitlines())

    pytest.importorskip("openmm")
    from openmm import app, unit

    loaded = app.PDBFile(io.StringIO(output))
    assert {atom.name: atom.element.atomic_number for atom in loaded.topology.atoms()} == {"OA": 8, "HB": 1, "HC": 1}
    assert {frozenset((a.name, b.name)) for a, b in loaded.topology.bonds()} == {
        frozenset(("OA", "HB")), frozenset(("OA", "HC")),
    }
    coords = np.asarray(loaded.positions.value_in_unit(unit.nanometer))
    trajectory = read_dcd(dcd_result.content)
    np.testing.assert_allclose(coords, trajectory.positions_nm[0], atol=5.01e-5)
    xyz = {atom.name: coords[atom.index] for atom in loaded.topology.atoms()}
    np.testing.assert_allclose([xyz["HB"] - xyz["OA"], xyz["HC"] - xyz["OA"]],
                               [[0.096, 0., 0.], [-0.024, 0.092, 0.]], atol=1e-4)
    np.testing.assert_allclose(loaded.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer),
                               np.diag([3.2, 3.4, 3.6]), atol=1e-12)
