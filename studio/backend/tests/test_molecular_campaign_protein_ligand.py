from pathlib import Path

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
pmd = pytest.importorskip("parmed")
from openmm import app, unit as u


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import molecular_campaign_protein_ligand
    return molecular_campaign_protein_ligand


def test_solvated_1xep_keeps_authored_pair_table_and_chemistry(tmp_path, provider):
    SOLUTE = provider.SOLUTE
    protein_ligand_fixture = provider.protein_ligand_fixture
    topology, reference, parm, positions = protein_ligand_fixture()
    original = pmd.load_file(str(SOLUTE.with_suffix(".prmtop")))
    atom_count = len(original.atoms)
    assert atom_count == 2615
    assert len(parm.atoms) > atom_count
    assert parm.residues[162].name == "UNL"
    assert sum(res.name in {"Cl-", "CLA"} for res in parm.residues) == 8
    assert abs(sum(atom.charge for atom in parm.atoms)) < 1e-6
    assert list((atom.name, atom.residue.name) for atom in parm.atoms[:atom_count]) == [
        (atom.name, atom.residue.name) for atom in original.atoms
    ]
    assert topology.getNumAtoms() == reference.getNumParticles() == len(positions)
    assert reference.getNumConstraints() == 0
    assert np.isfinite(positions).all()
    assert np.all(parm.box[:3] > 20)
    path = tmp_path / "model.prmtop"
    parm.write_parm(str(path))
    exported = pmd.load_file(str(path))
    np.testing.assert_allclose([a.mass for a in exported.atoms[:atom_count]], [a.mass for a in original.atoms], rtol=0, atol=0)
    np.testing.assert_allclose([a.charge for a in exported.atoms[:atom_count]], [a.charge for a in original.atoms], rtol=0, atol=1e-8)
    ntypes = original.ptr("ntypes")
    merged_ntypes = exported.ptr("ntypes")
    merged_types = dict(zip(original.parm_data["ATOM_TYPE_INDEX"], exported.parm_data["ATOM_TYPE_INDEX"][:atom_count]))
    for i in sorted(merged_types):
        for j in sorted(merged_types):
            src = original.parm_data["NONBONDED_PARM_INDEX"][(i-1)*ntypes+j-1]-1
            dst = exported.parm_data["NONBONDED_PARM_INDEX"][(merged_types[i]-1)*merged_ntypes+merged_types[j]-1]-1
            for key in ("LENNARD_JONES_ACOEF", "LENNARD_JONES_BCOEF"):
                assert original.parm_data[key][src] == exported.parm_data[key][dst]
    for terms, width, parameters in (
        ("bonds", 2, ("k", "req")),
        ("angles", 3, ("k", "theteq")),
        ("dihedrals", 4, ("phi_k", "per", "phase", "scee", "scnb")),
    ):
        def values(structure):
            result = []
            for term in getattr(structure, terms):
                indices = tuple(getattr(term, f"atom{i+1}").idx for i in range(width))
                if max(indices) < atom_count:
                    parameters_ = tuple(getattr(term.type, k) for k in parameters)
                    result.append((indices, bool(getattr(term, "ignore_end", False)), *parameters_))
            return sorted(result)
        assert values(exported) == values(original)

    decoder = app.AmberPrmtopFile(str(path), periodicBoxVectors=topology.getPeriodicBoxVectors())
    decoded = decoder.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=1 * u.nanometer,
                                   constraints=None, rigidWater=False, removeCMMotion=False)
    assert not any(isinstance(f, mm.CustomNonbondedForce) for f in decoded.getForces())
    source = app.AmberPrmtopFile(str(SOLUTE.with_suffix(".prmtop"))).createSystem(removeCMMotion=False)
    def exceptions(system):
        force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        result = {}
        for k in range(force.getNumExceptions()):
            i, j, charge, sigma, eps = force.getExceptionParameters(k)
            if max(i, j) < atom_count:
                epsilon = eps.value_in_unit(u.kilojoule_per_mole)
                result[tuple(sorted((i, j)))] = [charge.value_in_unit(u.elementary_charge**2), epsilon,
                                                 sigma.value_in_unit(u.nanometer) if epsilon else 0]
        return result
    before, after = exceptions(source), exceptions(decoded)
    assert len(before) == 14221 and before.keys() == after.keys()
    assert sum(any(c != 0 for c in p[:2]) for p in before.values()) == 6838
    np.testing.assert_allclose(list(before.values()), [after[k] for k in before], rtol=1e-8, atol=1e-10)

    from authored_amber_experiment import evaluate
    contexts = [mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
                for system in (reference, decoded)]
    (energy, force), (roundtrip_energy, roundtrip_force) = [evaluate(context, positions) for context in contexts]
    assert abs(energy - roundtrip_energy)/len(positions) < 2e-8
    np.testing.assert_allclose(force, roundtrip_force, rtol=0, atol=3e-4)


def test_provenance_and_observer_are_reproducible_and_image_invariant(provider):
    _, _, parm, positions = provider.protein_ligand_fixture()
    _, _, _, repeat = provider.protein_ligand_fixture()
    np.testing.assert_array_equal(positions, repeat)
    box = parm.box[:3] * 0.1
    observe = provider.make_protein_ligand_observer(box)
    values = observe(positions)
    assert values["nearest_protein_catechol_heavy_atom_nm"] == pytest.approx(0.2609, abs=1e-4)
    assert values["max_catechol_ring_bond_change_from_crystal_nm"] < 1e-12
    images = positions.copy()
    images[2601:2615:2] += box
    np.testing.assert_allclose(list(observe(images).values()), list(values.values()), atol=1e-12, rtol=0)
    provenance = provider.protein_ligand_provenance()
    assert provenance["structure_id"] == "1XEP"
    assert set(provenance["source_sha256"]) == {"protein_ligand.pdb", "protein_ligand.prmtop", "protein_ligand.inpcrd", "PROVENANCE.json"}
    assert all(len(digest) == 64 for digest in provenance["source_sha256"].values())
    assert len(provenance["solvent_xml_sha256"]) == 64


def test_rejects_padding_too_small_for_cutoff(provider):
    with pytest.raises(ValueError, match="padding"):
        provider.protein_ligand_fixture(padding_nm=0.2)
