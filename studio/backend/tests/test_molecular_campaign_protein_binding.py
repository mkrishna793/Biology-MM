import numpy as np
import pytest

from molecular_campaign_protein_binding import basin_labels, assess_sampling, periodic_torsion, thermal_frame_groups


def test_pocket_and_bulk_masks_and_transition_counts_are_distinct():
    contacts = [0.30, 0.55, 1.15, 0.35, 0.35, 1.0, 0.38]
    pose_shifts = [0.02, 0.4, 1.25, 0.5, 0.1, 1.0, 0.08]
    labels = basin_labels(contacts, pose_shifts)
    assert labels.tolist() == ["bound", "other", "bulk", "other", "bound", "bulk", "bound"]
    report = assess_sampling({"one": labels[:3], "two": labels[4:]}, same_prepared_origin=True)
    assert report["traces"]["one"]["bound_to_bulk"] == 1
    assert report["traces"]["one"]["bulk_to_bound"] == 0
    assert report["traces"]["two"]["bulk_to_bound"] == 1
    assert report["binding_free_energy_kj_mol"] is None
    assert not report["passes_reversibility_prerequisite"]


def test_no_affinity_from_bound_only_or_shared_origin_replicas():
    bound_only = np.repeat("bound", 100)
    traces = {"coarse": bound_only, "fine": bound_only}
    report = assess_sampling(traces, same_prepared_origin=True)
    assert all(value["bulk"] == 0 for value in report["traces"].values())
    assert report["binding_free_energy_kj_mol"] is None
    reversible = np.tile(["bound", "bulk"], 6)
    assert not assess_sampling({"one": reversible, "two": reversible},
                               same_prepared_origin=True)["passes_reversibility_prerequisite"]


def test_periodic_torsion_is_image_invariant():
    box = np.array([2.5, 2.2, 3.0])
    q = np.array([[0., 1., 0.], [0., 0., 0.], [.15, 0., 0.], [.15, 0., .2]])
    imaged = q + box * np.array([[0, 1, 0], [1, 0, 1], [-1, 1, 0], [1, 0, -1]])
    np.testing.assert_allclose(periodic_torsion(q, box), 90.0, atol=1e-10)
    np.testing.assert_allclose(periodic_torsion(imaged, box), 90.0, atol=1e-10)


def test_thermal_frames_preserve_burn_and_halves_without_duplicate_boundaries():
    steps = np.arange(0, 13, 2)
    groups = thermal_frame_groups(steps, {"burn_steps": 4, "measured_steps": 8, "sample_steps": 2})
    np.testing.assert_array_equal(steps[groups["burn"]], [0, 2, 4])
    np.testing.assert_array_equal(steps[groups["measurement"]], [6, 8, 10, 12])
    np.testing.assert_array_equal(steps[groups["first_half"]], [6, 8])
    np.testing.assert_array_equal(steps[groups["second_half"]], [10, 12])

    with pytest.raises(ValueError, match="exact completed thermal step schedule"):
        thermal_frame_groups(steps[:-1], {"burn_steps": 4, "measured_steps": 8, "sample_steps": 2})
