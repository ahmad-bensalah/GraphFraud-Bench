from dataclasses import replace

from gfb.data import ILLICIT
from gfb.diagnose import within_period
from gfb.evaluate import PERIODS, per_period


def test_periods_cover_the_test_window():
    assert PERIODS["before"][0] == 35
    assert PERIODS["before"][1] + 1 == PERIODS["after"][0] == 43
    assert PERIODS["after"][1] == 49


def test_the_check_finds_a_signal_only_when_there_is_one(graph):
    x = graph.x[:, 5:].copy()  # the synthetic signal sits in the first five columns
    noise = within_period(replace(graph, x=x), seeds=1)["after"]
    x[:, 0] += 5 * (graph.y == ILLICIT)
    signal = within_period(replace(graph, x=x), seeds=1)["after"]
    assert noise["auprc"]["mean"] < noise["random_score"] + 0.2
    assert signal["auprc"]["mean"] > 0.9


def test_per_period_scores_each_part_alone(graph):
    i = graph.labelled[graph.time[graph.labelled] >= 35]
    y, time = graph.y[i], graph.time[i]
    scores = y * 1.0
    scores[time >= 43] *= -1  # right before step 43, reversed after
    out = per_period(y, scores, time)
    assert out["auprc_before"] == 1.0
    assert out["auprc_after"] < 0.5
