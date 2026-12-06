import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from biology_mm import estimate_bar, estimate_fep


@pytest.mark.parametrize(("nf", "nr"), [(4, 4), (16, 4), (4, 16)])
def test_bar_constant_hamiltonian_offset_at_any_sample_ratio(nf, nr):
    result = estimate_bar(np.full(nf, 2.0), np.full(nr, -2.0))

    assert result["delta_F"] == pytest.approx(2.0, abs=1e-12)
    assert result["overlap"] == pytest.approx(1.0, abs=1e-12)
    assert result["se"] == pytest.approx(0.0, abs=1e-8)


def test_bar_matches_the_unequal_count_likelihood_and_reversed_states():
    forward = np.array([-0.4, 0.1, 0.6, 0.9, 1.2, 1.5, 2.0])
    reverse = np.array([-1.8, -0.75, 0.2])
    beta = 1.45
    log_ratio = math.log(forward.size / reverse.size)

    def score(delta_f):
        p_forward = expit(beta * (delta_f - forward) - log_ratio)
        p_reverse = expit(-beta * (delta_f + reverse) + log_ratio)
        return float(p_forward.sum() - p_reverse.sum())

    expected = brentq(score, -4.0, 4.0)
    result = estimate_bar(forward, reverse, beta=beta)
    swapped = estimate_bar(reverse, forward, beta=beta)

    assert result["delta_F"] == pytest.approx(expected, abs=1e-10)
    assert swapped["delta_F"] == pytest.approx(-expected, abs=1e-10)
    assert swapped["overlap"] == pytest.approx(result["overlap"], abs=1e-10)
    assert swapped["se"] == pytest.approx(result["se"], abs=1e-10)


def test_bar_resolves_mixed_saturation_when_both_acceptance_sums_round_equal():
    forward = np.array([-1000.0] * 4 + [1200.0] * 4)
    reverse = np.full(4, -1300.0)
    # The nearest opposing Fermi tails have equal multiplicity and balance at
    # their midpoint after the log(8/4) shift. The third tail is exp(-100) smaller.
    expected = 100.0 + math.log(2.0)

    assert estimate_bar(forward, reverse)["delta_F"] == pytest.approx(expected, abs=1e-10)
    assert estimate_bar(reverse, forward)["delta_F"] == pytest.approx(-expected, abs=1e-10)


def test_bar_root_is_not_limited_by_distant_work_outliers():
    forward = np.array([1.0, 1.0, 1.0, 1e200])
    reverse = np.full(4, -1.0)
    # The far sample contributes zero at the root. The other terms give
    # 3 sigmoid(F - 1) = 4 sigmoid(1 - F).
    expected = 1.0 + math.log(4.0 / 3.0)

    assert estimate_bar(forward, reverse)["delta_F"] == pytest.approx(expected, abs=1e-10)


def test_bar_can_center_large_finite_work_before_applying_beta():
    result = estimate_bar(np.full(9, 1e308), np.full(4, -1e308), beta=2.0)

    assert result["delta_F"] == 1e308
    assert result["overlap"] == pytest.approx(1.0, abs=1e-12)


def test_bar_reconstructs_a_finite_root_after_a_large_center_correction():
    beta, a = 5e-309, 1.7e308
    forward = np.array([-a])
    reverse = np.array([a] * 97 + [-a] * 2)
    log_ratio = math.log(forward.size / reverse.size)

    def score(f):
        return (expit(f - beta * forward - log_ratio).sum()
                - expit(-f - beta * reverse + log_ratio).sum())

    expected = brentq(score, -beta * a, beta * a) / beta
    assert estimate_bar(forward, reverse, beta)["delta_F"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("beta", [1e-10, 1e-18, np.nextafter(0.0, 1.0)])
def test_bar_preserves_the_weak_reduced_work_limit(beta):
    # In the weak-work limit the Fermi score is linear in the pooled work
    # values, and the uncertainty tends to their population SD / sqrt(N).
    work = np.array([1.0, 2.0, 3.0, 4.0, 2.0])
    result = estimate_bar(work[:3], -work[3:], beta=beta)

    assert result["delta_F"] == pytest.approx(float(work.mean()), abs=1e-9)
    assert result["se"] == pytest.approx(float(work.std()) / math.sqrt(work.size), abs=1e-9)


def test_bar_and_fep_on_unequal_harmonic_ensembles():
    # U0(x) = x^2/2 and U1(x) = x^2 at beta = 1, so ΔF = log(2)/2.
    rng = np.random.default_rng(202605)
    x_0 = rng.normal(0.0, 1.0, 12_000)
    x_1 = rng.normal(0.0, 1.0 / math.sqrt(2.0), 2_000)
    forward = 0.5 * x_0**2
    reverse = -0.5 * x_1**2
    expected = math.log(2.0) / 2.0

    assert estimate_fep(forward)["delta_F"] == pytest.approx(expected, abs=0.02)
    assert estimate_bar(forward, reverse)["delta_F"] == pytest.approx(expected, abs=0.02)
    assert estimate_bar(reverse, forward)["delta_F"] == pytest.approx(-expected, abs=0.02)
