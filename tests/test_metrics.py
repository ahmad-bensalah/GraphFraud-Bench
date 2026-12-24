import json
from pathlib import Path

import numpy as np
import pytest

from gfb.cli import main
from gfb.data import WINDOWS
from gfb.evaluate import METRICS, best_threshold, evaluate, hits_at, mean_std, per_step
from gfb.models import VARIANTS
from gfb.report import TABLES, fill

Y = np.array([0, 1, 0, 1, 0, 0])


def test_perfect_and_reversed_scores():
    scores = Y + np.linspace(0, 0.1, 6)
    good = evaluate(Y, scores, 0.5)
    assert all(good[m] == 1.0 for m in METRICS)
    assert evaluate(Y, -scores, 0.5)["auroc"] == 0.0


def test_recall_at_k_uses_the_number_of_illicit_nodes():
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.0, 0.0])  # top 2 holds one of the two
    assert evaluate(Y, scores, 0.5)["recall_at_k"] == 0.5
    assert hits_at(Y, scores, 500) == 2


def test_threshold_separates_when_it_can():
    scores = np.array([0.1, 0.7, 0.2, 0.9, 0.3, 0.4])
    assert best_threshold(Y, scores) == 0.7


def test_per_step_is_empty_when_a_class_is_missing():
    rows = per_step(Y, np.arange(6.0), np.array([1, 1, 1, 2, 2, 3]), 0.5)
    assert [r["time_step"] for r in rows] == [1, 2, 3]
    assert rows[2]["auprc"] is None and rows[0]["auprc"] is not None


def test_mean_std_uses_the_sample_std():
    assert mean_std([1.0, 3.0]) == {"mean": 2.0, "std": pytest.approx(2**0.5)}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    args = ["run", "--data", "synthetic", "--model", "logreg,xgb", "--seeds", "2"]
    assert main([*args, "--out", str(out)]) == 0
    return out, json.loads((out / "metrics.json").read_text())


def test_cli_writes_metrics_of_the_right_shape(run):
    out, metrics = run
    n_steps = WINDOWS["test"][1] - WINDOWS["test"][0] + 1
    for m in metrics["models"].values():
        assert len(m["runs"]) == 2
        assert len(m["per_step"]) == 2 * n_steps
        assert set(METRICS) <= set(m["summary"])
        assert m["peak_memory_mb"] > 0
        assert all(0 <= r[k] <= 1 for r in m["runs"] for k in METRICS)
    for name in ("summary.csv", "per_seed.csv", "per_step.csv", "auprc_per_step.png"):
        assert (out / name).exists()


def test_report_refuses_synthetic_numbers(run):
    with pytest.raises(SystemExit):
        main(["report", "--out", str(run[0])])


def test_variants_have_a_small_grid():
    assert all(1 <= len(v.grid) <= 4 for v in VARIANTS.values())


def test_readme_tables_match_metrics_json():
    """Every table in the README is generated, so nobody can edit a number by hand."""
    path = Path("reports/metrics.json")
    if not path.exists():
        pytest.skip("no Elliptic run in reports/ yet")
    readme = Path("README.md").read_text()
    assert all(f"<!-- {t}:start -->" in readme for t in TABLES)
    assert fill(readme, json.loads(path.read_text())) == readme
