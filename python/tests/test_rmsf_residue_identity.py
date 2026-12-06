"""Residue matching checks with small synthetic RMSF/coordinate fixtures."""

from dataclasses import asdict
import json

import numpy as np
import pytest

from biology_mm import compute_per_residue_rmsf, evaluate_atlas_flexibility


IDS = (("A", 7, ""), ("A", 7, "A"), ("B", 7, ""), ("B", 8, ""))


def test_reordered_reference_matches_chain_and_insertion_code():
    report = evaluate_atlas_flexibility(
        "synthetic", [1, 2, 3, 4], [7, 3, 9, 5],
        pred_residue_ids=IDS,
        ref_residue_ids=json.loads(json.dumps([IDS[i] for i in [2, 0, 3, 1]])),
    )
    payload = json.loads(json.dumps(asdict(report)))
    assert payload["n_residues"] == 4
    assert payload["pearson_r"] == pytest.approx(1)
    assert payload["spearman_rho"] == pytest.approx(1)
    assert payload["rmse_ang"] == pytest.approx(np.sqrt(54 / 4))
    assert payload["residue_ids"] == [list(key) for key in IDS]
    assert payload["matching"] == "residue_identity"


@pytest.mark.parametrize("ref_ids, message", [
    ([IDS[0], IDS[1], IDS[1], IDS[3]], "duplicate"),
    ([IDS[0], IDS[1], IDS[2], ("C", 8, "")], "missing"),
    (IDS[:3], "length"),
])
def test_refuses_ambiguous_identity_alignment(ref_ids, message):
    with pytest.raises(ValueError, match=message):
        evaluate_atlas_flexibility(
            "synthetic", [1, 2, 3, 4], [1, 2, 3, 4],
            pred_residue_ids=IDS, ref_residue_ids=ref_ids,
        )


def test_lengths_and_explicit_keys_are_required():
    with pytest.raises(ValueError, match="equal length"):
        evaluate_atlas_flexibility("synthetic", [1, 2, 3, 4], [1, 2, 3])
    with pytest.raises(ValueError, match="both"):
        evaluate_atlas_flexibility("synthetic", [1] * 4, [1] * 4, pred_residue_ids=IDS)
    result = evaluate_atlas_flexibility("synthetic", [1, 2, 3, 4], [4, 3, 2, 1])
    assert result.pearson_r == pytest.approx(-1)
    assert result.matching == "prealigned"


def test_grouped_trajectory_retains_distinct_keys_and_returned_value_order():
    base = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 1, 1]], dtype=float)
    changed = base.copy()
    changed[:, 2] += np.array([0.02, 0.07, -0.04, 0.01, 0.15])
    frames = np.stack([base, changed])
    labels = [IDS[2], IDS[1], IDS[0], IDS[1], IDS[3]]
    values, keys = compute_per_residue_rmsf(frames, labels, return_residue_ids=True)
    individual = compute_per_residue_rmsf(frames)
    assert keys == IDS
    np.testing.assert_allclose(values, [individual[2], np.mean(individual[[1, 3]]), individual[0], individual[4]])
    legacy, legacy_keys = compute_per_residue_rmsf(frames, [2, 1, 0, 1, 3], return_residue_ids=True)
    np.testing.assert_allclose(legacy, values)
    assert legacy_keys == (0, 1, 2, 3)
