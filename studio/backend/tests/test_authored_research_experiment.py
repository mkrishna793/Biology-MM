"""The public authored workflow produces checked and recoverable research data."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("openmm")
pytest.importorskip("parmed")


def test_authored_research_experiment(tmp_path):
    path = Path(__file__).parent.parent / "examples" / "authored_amber_experiment.py"
    spec = importlib.util.spec_from_file_location("authored_amber_experiment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    report = module.run_experiment(tmp_path, production_steps=4, warmup_steps=6)

    assert report["force_model"]["nonbonded_method"] == "PME"
    assert report["constraints"] == 0
    assert report["nonexcluded_one_four_pairs"] == 1
    assert report["minimization"]["energy_decrease_kj_mol"] > 0
    assert report["minimization"]["converged"]
    assert report["restart"]["maximum_position_error_nm"] < 5e-8
    assert report["references"]["maximum_force_error_kj_mol_nm"] < 0.01
    assert report["exports"]["steps"] == [0, 1, 3, 4]
    assert (tmp_path / "production.xtc").stat().st_size > 0
    assert (tmp_path / "report.json").is_file()
