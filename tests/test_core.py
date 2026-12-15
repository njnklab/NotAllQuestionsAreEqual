"""CPU checks on generated arrays. No cohort, data access or checkpoints needed."""

import importlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from sense.models.exact_sum_dp import conditional_marginals, observed_log_prob
from sense.models.sparse_control import fit_control_prior


@pytest.fixture(scope="module")
def analysis():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        yield importlib.import_module("conditional")
    finally:
        sys.path.pop(0)
        torch.set_num_threads(old_threads)


def test_probability_tables_agree_with_enumeration():
    """Exhaustively sum over three items with multiple mixture components."""
    g = torch.Generator().manual_seed(17)

    def draw(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.double)

    items = draw(2, 3, 4).log_softmax(-1)
    mix = draw(2).log_softmax(-1)
    evidence = draw(1, 3, 4)
    profiles = torch.tensor(list(itertools.product(range(4), repeat=3)))
    totals = profiles.sum(1)
    j = torch.arange(3)
    weights = (mix[:, None] + items[:, j, profiles].sum(-1)).logsumexp(0) + evidence[
        0, j, profiles
    ].sum(-1)
    probs, partition = conditional_marginals(items, mix, evidence)
    lp = observed_log_prob(items, mix, evidence.expand(len(profiles), -1, -1), profiles)
    for total in range(10):
        mask = totals == total
        z = weights[mask].logsumexp(0)
        torch.testing.assert_close(partition[0, total], z)
        torch.testing.assert_close(lp[mask], weights[mask] - z)
        direct = (weights[mask] - z).exp() @ torch.nn.functional.one_hot(
            profiles[mask], 4
        ).double().flatten(1)
        torch.testing.assert_close(probs[0, total].flatten(), direct)
    torch.testing.assert_close(
        (probs[0] @ torch.arange(4, dtype=torch.double)).sum(-1),
        torch.arange(10, dtype=torch.double),
    )


def test_observed_profiles_and_gradients():
    g = torch.Generator().manual_seed(23)
    y = torch.randint(4, (20, 8), generator=g)
    prior = fit_control_prior(y, components=1)
    evidence = torch.randn(20, 8, 4, generator=g, requires_grad=True)
    lp = prior.log_prob(evidence, y)
    shift = torch.arange(4, dtype=torch.float32) * 0.25
    torch.testing.assert_close(
        lp, prior.log_prob(evidence + shift, y), atol=5e-6, rtol=1e-6
    )
    lp.mean().backward()
    assert torch.isfinite(evidence.grad).all()
    with pytest.raises(ValueError):
        prior.log_prob(evidence, y + 0.5)
    with pytest.raises(ValueError):
        fit_control_prior(y + 4)


def test_held_out_scoring_uses_matched_pairs(analysis):
    rng = np.random.default_rng(41)
    values = rng.normal(size=(60, 3))
    estimates = importlib.import_module("decompose").summarize(
        "synthetic", "full", values
    )
    assert estimates["delta_joint"] == pytest.approx(
        estimates["delta_total"] + estimates["delta_profile"]
    )
    direct = analysis.d.paired_bootstrap(
        values[:, 2], values[:, 1], np.ones(len(values), dtype=bool)
    )
    for target, key in [
        ("delta_profile", "diff"),
        ("delta_profile_lo", "ci95_lo"),
        ("delta_profile_hi", "ci95_hi"),
    ]:
        assert estimates[target] == pytest.approx(direct[key])


def test_standardization_trains_on_training_rows_only(analysis):
    rng = np.random.default_rng(27)
    tr = rng.normal(size=(15, 30))
    va = rng.normal(size=(8, 30))
    train, valid = analysis.d.standardize_and_project(tr, va)
    changed, new_valid = analysis.d.standardize_and_project(tr, va + 5.0)
    np.testing.assert_allclose(train, changed)
    assert not np.allclose(valid, new_valid)


def test_generated_inputs_and_power(analysis):
    sim = importlib.import_module("simulation_power")
    rng = np.random.default_rng(33)
    for regime, k in [("sparse_k2", 2), ("dense_all", 8)]:
        x, y, drivers = sim._simulate_conditional_cohort(100, 0.34, regime, rng)
        assert len(drivers) == k
        assert x.shape == (100, 64) and y.shape == (100, 8)
        assert ((0 < y.sum(1)) & (y.sum(1) < 24)).all()
        counts = analysis.profile_counts(y)
        assert counts["pairs_same_positive_total"] >= counts["pairs_different_profiles"]
    estimates = sim._fast_5fold_cond_eval(x, y, torch.device("cpu"))
    assert np.isfinite(estimates["diff"])
    assert estimates["detected"] == (estimates["ci95_lo"] > 0)


def test_route_reference_and_fold_sensitivity(analysis, tmp_path):
    """Exercise both evaluations without using real recordings or cached predictions."""
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(61)
    y = rng.integers(0, 4, size=(96, 8))
    y[:16] = 0
    y[16:32] = 0
    y[16:32, :3] = 1
    y[32:48] = 1
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    fold = np.full(len(y), -1)
    for k, (_, va) in enumerate(cv.split(y, analysis.d.severity_strata(y))):
        fold[va] = k
    for part in ("inputs", "preds", "results"):
        (tmp_path / part).mkdir()
    np.savez(tmp_path / "inputs/edaic.npz", y=y, fold=fold)
    direct = rng.uniform(0, 3, size=y.shape)
    inner = np.where(fold[None, :] == np.arange(5)[:, None], np.nan, 0.0)
    np.savez(tmp_path / "preds/edaic_synthetic.npz", direct_oof=direct, s_inner=inner)
    np.savez(
        tmp_path / "results/edaic_synthetic_errors.npz",
        direct=np.square(direct - y).mean(1),
        total_only=np.square(1.0 - y).mean(1),
    )
    ref = importlib.import_module("route_reference")
    rows = ref.compute(tmp_path, ["synthetic"], "edaic", 128)
    assert [row["n"] for row in rows] == [len(y), np.count_nonzero(y.sum(1))]
    for row in rows:
        assert row["delta_rmse"] == pytest.approx(
            row["rmse_direct"] - row["rmse_total_only"]
        )
    joint = rng.normal(size=(2, len(y)))
    sensitive = analysis.sensitivity(y, fold, joint, fold != 0)
    assert (
        sensitive["omit_fold_1"]["diff"] == sensitive["speaker_labelled_only"]["diff"]
    )
