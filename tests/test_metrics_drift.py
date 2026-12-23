from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from paper_triage.evaluate import bootstrap_ci, evaluate
from paper_triage.monitoring.drift import categorical_psi, numeric_psi, oov_rate, psi


def test_metrics_match_hand_calculation() -> None:
    # 2 classes, 6 samples: class 0 -> TP=2, FP=1, FN=1; class 1 -> TP=2, FP=1, FN=1
    y = np.array([0, 0, 0, 1, 1, 1])
    pred = np.array([0, 0, 1, 1, 1, 0])
    proba = np.eye(2)[pred] * 0.8 + 0.1
    res = evaluate(y, proba, ["a", "b"], n_boot=50)
    assert res.metrics["accuracy"] == pytest.approx(4 / 6)
    assert res.per_class["a"]["precision"] == pytest.approx(2 / 3)
    assert res.per_class["a"]["recall"] == pytest.approx(2 / 3)
    assert res.metrics["macro_f1"] == pytest.approx(2 / 3)
    assert res.confusion == [[2, 1], [1, 2]]
    # log loss = -mean(log p_true): 4 samples with p=0.9, 2 with p=0.1
    expected = -(4 * math.log(0.9) + 2 * math.log(0.1)) / 6
    assert res.metrics["log_loss"] == pytest.approx(expected)


def test_bootstrap_interval_contains_estimate() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 500)
    pred = np.where(rng.random(500) < 0.8, y, (y + 1) % 3)
    ci = bootstrap_ci(y, pred, n_boot=300)
    acc = float((y == pred).mean())
    assert ci["accuracy"][0] < acc < ci["accuracy"][1]
    assert ci["accuracy"][1] - ci["accuracy"][0] < 0.1


def test_psi_known_value() -> None:
    # (0.9-0.5) ln(0.9/0.5) + (0.1-0.5) ln(0.1/0.5) = 0.4 ln 1.8 + 0.4 ln 5
    value = psi(np.array([50.0, 50.0]), np.array([90.0, 10.0]))
    assert value == pytest.approx(0.4 * math.log(1.8) + 0.4 * math.log(5), rel=1e-4)


def test_psi_zero_for_identical() -> None:
    ref = pd.Series(["a", "b", "b", "c"] * 10)
    assert categorical_psi(ref, ref.copy()) == pytest.approx(0.0, abs=1e-9)


def test_numeric_psi_detects_shift() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(1000, 100, 5000)
    assert numeric_psi(ref, rng.normal(1000, 100, 5000)) < 0.02
    assert numeric_psi(ref, rng.normal(1300, 100, 5000)) > 0.25


def test_oov_rate() -> None:
    assert oov_rate(["alpha beta gamma"], ["alpha beta delta epsilon"]) == pytest.approx(0.5)
