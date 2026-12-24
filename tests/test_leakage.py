"""These tests fail if information from the test period reaches training."""

from dataclasses import replace

import numpy as np
import pytest

from gfb.data import ILLICIT, LICIT, UNKNOWN, WINDOWS, LeakageError, window
from gfb.features import neighbour_features
from gfb.models import VARIANTS
from gfb.train import fit, prepare, run_variant

FAST = {
    "logreg": {},
    "xgb": {"max_depth": 3},
    "xgb_graph": {"max_depth": 3},
    "gcn": {"hidden": 16, "max_epochs": 10},
    "sage": {"hidden": 16, "max_epochs": 10},
    "gat": {"hidden": 16, "max_epochs": 10},
}


def corrupt_test_period(graph, labels_only):
    """Flip every test label and, if asked, replace the test features with noise."""
    y, x = graph.y.copy(), graph.x.copy()
    test = graph.time >= WINDOWS["test"][0]
    y[test & (graph.y == LICIT)] = ILLICIT
    y[test & (graph.y == ILLICIT)] = LICIT
    if not labels_only:
        x[test] = 1000.0
    return replace(graph, x=x, y=y)


def fitted(graph, name):
    variant = VARIANTS[name]
    train, val = (prepare(window(graph, w), variant) for w in ("train", "val"))
    return fit(variant, FAST[name], 0, train, val)


@pytest.mark.parametrize("name", FAST)
@pytest.mark.parametrize("labels_only", [True, False], ids=["labels", "labels+features"])
def test_test_period_has_no_effect_on_training(graph, name, labels_only):
    """Train twice, once with a corrupted test period. The two models must be identical."""
    probe = window(graph, "test")
    clean = fitted(graph, name).score(probe)
    poisoned = fitted(corrupt_test_period(graph, labels_only), name).score(probe)
    np.testing.assert_array_equal(clean, poisoned)


def test_corruption_would_be_visible(graph):
    """Control: the same corruption inside the train window does change the model."""
    bad = graph.y.copy()
    early = graph.time <= WINDOWS["train"][1]
    bad[early & (graph.y != UNKNOWN)] = 1 - bad[early & (graph.y != UNKNOWN)]
    probe = window(graph, "test")
    clean = fitted(graph, "xgb").score(probe)
    assert not np.array_equal(clean, fitted(replace(graph, y=bad), "xgb").score(probe))


@pytest.mark.parametrize("slot", ["train", "val"])
def test_guard_refuses_test_nodes(graph, slot):
    parts = {"train": window(graph, "train"), "val": window(graph, "val")}
    parts[slot] = window(graph, "test")
    with pytest.raises(LeakageError):
        fit(VARIANTS["logreg"], {}, 0, parts["train"], parts["val"])


def test_neighbour_features_ignore_labels_and_later_windows(graph):
    before = neighbour_features(window(graph, "train"))
    after = neighbour_features(window(corrupt_test_period(graph, labels_only=False), "train"))
    np.testing.assert_array_equal(before, after)


def test_settings_and_threshold_do_not_depend_on_test_labels(graph):
    clean = run_variant("logreg", graph, seeds=1)
    poisoned = run_variant("logreg", corrupt_test_period(graph, labels_only=True), seeds=1)
    assert clean["settings"] == poisoned["settings"]
    assert clean["runs"][0]["threshold"] == poisoned["runs"][0]["threshold"]
    assert clean["runs"][0]["auprc"] != poisoned["runs"][0]["auprc"]
