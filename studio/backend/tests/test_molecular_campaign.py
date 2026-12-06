import sys
from pathlib import Path

import pytest

mm = pytest.importorskip("openmm")
pytest.importorskip("parmed")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from authored_amber_experiment import make_fixture
from molecular_campaign import inventory, run_campaign


def fixture():
    parm, system, _, positions, _ = make_fixture()
    return parm.topology, system, parm, positions


def test_public_molecular_campaign_checks_optimal_state_and_reload(tmp_path):
    report = run_campaign(
        tmp_path, fixture, duration_ps=0.02, dt_ps=0.001,
        sample_ps=0.004, warmup_ps=0.01,
    )
    assert report["status"] == "passed"
    assert report["atoms"] == 176
    assert report["topology"]["scaled_1_4_pairs"] > 0
    assert report["coarse"]["steps"] == 20
    assert report["fine"]["steps"] == 40
    assert report["coarse"]["reference"]["sample_count"] == 3
    assert report["coarse"]["restart"]["q_delta_nm"] < 5.1e-9
    assert report["coarse"]["exports"]["frames"] == 8
    assert (tmp_path / "report.json").is_file()
    restarted = run_campaign(
        tmp_path / "reused", fixture, duration_ps=0.02, dt_ps=0.001,
        sample_ps=0.004, warmup_ps=0.01, prepared_from=tmp_path,
    )
    assert restarted["status"] == "passed"
    assert restarted["coarse"]["nve_band_kj_mol_atom"] == report["coarse"]["nve_band_kj_mol_atom"]
    assert restarted["input_sha256"]["prepared.rst7"] == report["input_sha256"]["prepared.rst7"]


def test_public_campaign_uses_explicit_ewald_accuracy_for_reference_and_restart(tmp_path):
    report = run_campaign(
        tmp_path, fixture, duration_ps=0.02, dt_ps=0.001,
        sample_ps=0.004, warmup_ps=0.01, ewald_error_tolerance=1e-6,
        public_preparation=True,
    )
    assert report["status"] == "passed"
    assert report["nonbonded"]["ewald_error_tolerance"] == 1e-6
    assert report["preparation"]["Studio_BAOAB_ps"] == 0.01
    assert report["preparation"]["dt_ps"] == 0.0005
    assert report["coarse"]["reference"]["sample_count"] == 3
    assert report["coarse"]["restart"]["q_delta_nm"] < 5.1e-9


def test_campaign_refuses_imprecise_duration_before_running(tmp_path):
    def unexpected():
        pytest.fail("invalid schedule must be rejected before fixture generation")

    with pytest.raises(ValueError, match="whole steps"):
        run_campaign(tmp_path, unexpected, duration_ps=.021, sample_ps=.004)


def test_campaign_rejects_output_alias_of_prepared_source_before_writing(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    topology = source / "model.prmtop"
    topology.write_bytes(b"original topology")
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)

    with pytest.raises(ValueError, match="output must differ from prepared source"):
        run_campaign(alias, fixture, prepared_from=source, provenance={"replacement": True})

    assert topology.read_bytes() == b"original topology"
    assert list(source.iterdir()) == [topology]


def test_torsion_inventory_counts_only_terms_with_nonzero_amplitude():
    _, system, _, _ = fixture()
    before = inventory(system)
    torsions = mm.PeriodicTorsionForce()
    system.addForce(torsions)
    torsions.addTorsion(0, 1, 2, 3, 1, 0.0, 0.0)
    assert inventory(system) == before
    torsions.addTorsion(0, 1, 2, 3, 2, 0.0, 0.3)
    assert inventory(system)["torsions"] == before["torsions"] + 1
