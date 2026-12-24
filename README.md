<p align="center">
  <img src="assets/graphfraud-logo.svg" alt="GraphFraud-Bench logo: a small transaction graph on a dark green tile, one node ringed in orange, and a dashed line that separates the past from the future" width="168">
</p>

<h1 align="center">GraphFraud-Bench</h1>

<p align="center">
  A small benchmark of fraud detection on a real Bitcoin transaction graph:<br>
  trees with neighbour features against GNNs, trained on the past and tested on the future.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/PyG-2.8.1-3C2179?logo=pyg&logoColor=white" alt="PyTorch Geometric 2.8.1">
  <img src="https://img.shields.io/badge/XGBoost-3.5.0-1F6F5C" alt="XGBoost 3.5.0">
  <a href="https://github.com/ahmad-bensalah/GraphFraud-Bench/actions/workflows/ci.yml"><img src="https://github.com/ahmad-bensalah/GraphFraud-Bench/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/tests-49-2F855A?logo=pytest&logoColor=white" alt="49 tests">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#five-hundred-reviews">Scenario</a>
  ·
  <a href="#architecture">Architecture</a>
  ·
  <a href="#data-and-split">Data and split</a>
  ·
  <a href="#results">Results</a>
  ·
  <a href="#what-i-learned">What I learned</a>
  ·
  <a href="#local-setup">Local setup</a>
</p>

<br>

Graph neural networks are the usual choice for fraud on a transaction graph.
[GADBench](https://arxiv.org/abs/2306.12251) found that gradient-boosted trees
with simple neighbour features can beat them. A random split makes either
side look better than it is, because the model learns from the same weeks it
is tested on. GraphFraud-Bench runs six models on the Elliptic Bitcoin graph
under one rule: train on the past, test on the future. A test proves that the
test period cannot reach training, and every number in this file is generated
from the run's own output.

## Five hundred reviews

<p align="center">
  <img src="assets/scenario.gif" alt="Three panels. 1: Salma, a compliance analyst, can review 500 of the 16,670 labelled transactions of the test period; 1,083 of them are illicit. 2: Salma asks which model puts the most illicit transactions on top; every model learns from older weeks and is scored on later ones. 3: Among the top 500, XGBoost finds 500 illicit transactions, GraphSAGE 363, and a random pick about 32, mean over 5 seeds. Here the trees beat the GNNs." width="900">
</p>

Salma reviews Bitcoin transactions for a compliance team. She has time to open
500 of them. The model gives every transaction a score, and she starts from the
top. The models learned from older transactions only, as they would in real
life. Which one puts the most illicit transactions in front of her?

<!-- story:start -->
The test period holds 16,670 labelled transactions, and 1,083 of them are illicit. Picking 500 at random would find about 32. Illicit transactions among each model's top 500, mean over 5 seeds: XGBoost 500, XGBoost + neighbours 500, GraphSAGE 363, GCN 324, GAT 270, Logistic regression 51.
<!-- story:end -->

Salma is invented. The counts are not: they come from
[`reports/metrics.json`](reports/).

## At a glance

- **Data.** The Elliptic Bitcoin dataset. Nodes are transactions, edges are
  payment flows, and labels are illicit, licit or unknown.
- **Question.** Do GNNs beat gradient-boosted trees that get simple neighbour
  features? [GADBench](https://arxiv.org/abs/2306.12251) found that such trees
  can beat GNNs built for this task.
- **Six models.** Logistic regression, XGBoost, XGBoost with neighbour
  features, GCN, GraphSAGE and GAT.
- **Split.** By time, with no shuffling. A test corrupts the whole test period
  and checks that every trained model stays identical.
- **Answer.** On this dataset, no. XGBoost is far ahead, and the neighbour
  features add almost nothing to it. Over steps 43-49 together, every model is
  close to random.
- **Numbers.** 5 seeds, mean ± standard deviation. Every table is generated
  from `reports/metrics.json`, and a test fails if one is edited by hand.

## Architecture

<p align="center">
  <img src="docs/architecture.gif" alt="Animated diagram, How GraphFraud-Bench Tests Fraud Models: six models learn from older Bitcoin transactions and are scored on later ones." width="900">
</p>

`python -m gfb run` loads Elliptic through PyTorch Geometric and checks it,
cuts it into three time windows, fits each model on the first two, scores the
third once per seed, and writes `reports/`. `python -m gfb report` then fills
the tables of this file from `reports/metrics.json`.

<details>
<summary>Static diagram</summary>

<p align="center">
  <img src="docs/architecture.svg" alt="Architecture diagram. The Elliptic graph is loaded through PyTorch Geometric and checked: no edge may join two time steps, and the test mask must equal the one PyG publishes. The graph is cut into three separate windows: train, steps 1 to 29; validation, steps 30 to 34; test, steps 35 to 49. Six models are fitted on the train and validation windows only. A leakage guard, drawn as a red dashed line, stands between them and the test window, which is only scored. Metrics over 5 seeds go to reports/metrics.json and the CSV files, and the README tables are generated from them." width="900">
</p>

</details>

Each model runs in its own process, so its peak memory is its own. Every model
has the same two methods, `fit(train, val)` and `score(window)`.

| Model | What it sees | How it is trained |
|---|---|---|
| Logistic regression | Node features | Balanced class weights |
| XGBoost | Node features | Early stopping on validation AUPRC |
| XGBoost + neighbours | Node features, mean and max of the neighbours' features, in-degree, out-degree, number of 2-hop nodes | Same as above |
| GCN, GraphSAGE, GAT | Node features and edges in both directions, 2 layers | Class-weighted loss, full batch, early stopping on validation AUPRC |

Each model has at most four settings to choose from. The choice uses seed 0
and the validation window.

## Data and split

<!-- split:start -->
| Window | Time steps | Nodes | Edges | Illicit | Licit | Unknown | Illicit among labelled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1-29 | 120,804 | 140,223 | 2,871 | 23,510 | 94,423 | 10.9 % |
| val | 30-34 | 15,461 | 16,620 | 591 | 2,922 | 11,948 | 16.8 % |
| test | 35-49 | 67,504 | 77,512 | 1,083 | 15,587 | 50,834 | 6.5 % |
<!-- split:end -->

**Why by time.** Fraud changes, and a model in use only knows the past. A
random split would let it learn from the same weeks it is tested on.

**Where the split comes from.** [Weber et al. (2019)](https://arxiv.org/abs/1908.02591)
train on time steps 1 to 34 and test on 35 to 49. The paper describes no
validation set. Early stopping, the grid and the F1 threshold need one, so
steps 30 to 34 are taken from the training side. The test period is unchanged.
The models here therefore train on less data than those in the paper, and are
not refitted on steps 1 to 34 afterwards.

**Unknown labels** are never used as negatives. They are in no loss and no
metric. Unknown transactions stay in the graph, so they count as neighbours.

**How leakage is prevented:**

1. `window()` cuts the graph into three separate objects. An edge is kept only
   if both ends are in the same window, so neighbour features cannot cross.
2. `fit()` receives the train and validation windows. It raises `LeakageError`
   if a node from another period is in them.
3. Loading fails if any edge joins two time steps. The paper says none does;
   the code checks it.
4. Feature scaling is fitted on the train window only.
5. [`tests/test_leakage.py`](tests/test_leakage.py) flips every test label,
   replaces the test features with noise, trains each of the six models again,
   and requires identical scores. A control test makes the same change inside
   the train window and checks that the model does change.

**What this cannot prevent.** The published features have a leak of their own.
[Šafář et al. (2026)](https://doi.org/10.1016/j.fsidi.2026.302124) rebuilt them
and report that only the first 21 of the 94 local features describe the
transaction itself. The others are statistics of the addresses involved,
computed once at a block after the test period, so a training row can hold
later activity. No split removes that. This is why the ablation below also
runs on the transaction features alone. They also report that values were scaled over the
whole dataset. That part does little harm here: trees ignore scaling, and the
other models are scaled again on the train window.

## Results

<!-- results:start -->
| Model | AUROC | AUPRC | Recall@K | F1 (illicit) | Illicit in top 500 |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.848 ± 0.000 | 0.205 ± 0.000 | 0.251 ± 0.000 | 0.304 ± 0.000 | 51.0 ± 0.0 |
| XGBoost | 0.922 ± 0.005 | 0.791 ± 0.002 | **0.739** ± 0.001 | **0.751** ± 0.010 | **500.0** ± 0.0 |
| XGBoost + neighbours | **0.924** ± 0.003 | **0.794** ± 0.001 | 0.737 ± 0.002 | 0.741 ± 0.014 | 499.8 ± 0.4 |
| GCN | 0.870 ± 0.009 | 0.453 ± 0.064 | 0.508 ± 0.056 | 0.505 ± 0.050 | 324.4 ± 54.3 |
| GraphSAGE | 0.869 ± 0.004 | 0.527 ± 0.022 | 0.540 ± 0.023 | 0.540 ± 0.022 | 362.8 ± 32.1 |
| GAT | 0.844 ± 0.009 | 0.402 ± 0.046 | 0.454 ± 0.017 | 0.451 ± 0.016 | 270.0 ± 44.0 |
<!-- results:end -->

Best value per column in bold. K is the number of illicit transactions in the
test period, so Recall@K equals Precision@K. The F1 threshold is the one with
the best F1 on validation. Logistic regression is deterministic, so its
standard deviation is zero.

### Does the graph help?

<!-- ablation:start -->
| Model | Validation, with graph | Validation, without | Difference | Test, with graph | Test, without | Difference |
| --- | --- | --- | --- | --- | --- | --- |
| GCN | 0.836 ± 0.012 | 0.864 ± 0.013 | -0.027 | 0.453 ± 0.064 | 0.458 ± 0.053 | -0.006 |
| GraphSAGE | 0.956 ± 0.002 | 0.879 ± 0.010 | +0.077 | 0.527 ± 0.022 | 0.436 ± 0.032 | +0.091 |
| GAT | 0.907 ± 0.016 | 0.861 ± 0.013 | +0.046 | 0.402 ± 0.046 | 0.462 ± 0.039 | -0.060 |
| XGBoost | 0.989 ± 0.001 | 0.989 ± 0.002 | 0.000 | 0.794 ± 0.001 | 0.791 ± 0.002 | +0.003 |
| GraphSAGE, 20 transaction features | 0.651 ± 0.030 | 0.526 ± 0.008 | +0.125 | 0.258 ± 0.032 | 0.419 ± 0.168 | -0.161 |
| XGBoost, 20 transaction features | 0.796 ± 0.008 | 0.713 ± 0.008 | +0.082 | 0.613 ± 0.007 | 0.657 ± 0.013 | -0.044 |
<!-- ablation:end -->

"Without" means no edges for the GNNs and no neighbour features for XGBoost.
Each row has its own grid search. The first four rows need care: 72 of the
published features are already statistics of a transaction's direct neighbours,
so even "without the graph" those models see part of it. The last two rows use
20 features that describe the transaction itself, which is the cleaner test.

### Time and memory

<!-- cost:start -->
| Model | One fit | Score the test set | Peak memory | Chosen on validation |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.8 ± 0.0 s | 0.01 s | 1.06 GB | alpha=1.0 |
| XGBoost | 4.6 ± 0.6 s | 0.04 s | 1.22 GB | max_depth=8, weighted=True |
| XGBoost + neighbours | 23.8 ± 3.7 s | 1.33 s | 1.66 GB | max_depth=8, weighted=True |
| GCN | 60.8 ± 9.5 s | 0.14 s | 1.54 GB | hidden=64, lr=0.01 |
| GraphSAGE | 87.1 ± 14.0 s | 0.16 s | 1.65 GB | hidden=64, lr=0.01 |
| GAT | 68.6 ± 14.4 s | 0.12 s | 1.88 GB | hidden=64, lr=0.01 |
<!-- cost:end -->

CPU only, on 2 cores. Memory is the peak of the whole process, dataset included.
The full run, with the grids and both ablations, took 47 minutes.

## Per time step

<!-- figure:start -->
<p align="center">
  <img src="reports/auprc_per_step.png" alt="Six line charts, one per model, of the test AUPRC at time steps 35 to 49. Each chart shows its model in blue, the other five in grey and the score of a random ranking as a dashed line. The table below has the values." width="900">
</p>
<!-- figure:end -->

<!-- steps:start -->
| Time step | Illicit | Labelled | Random score | Best AUPRC | Worst AUPRC |
| --- | --- | --- | --- | --- | --- |
| 35 | 182 | 1341 | 0.136 | 0.991 (XGBoost) | 0.595 (Logistic regression) |
| 36 | 33 | 1708 | 0.019 | 0.981 (XGBoost) | 0.139 (Logistic regression) |
| 37 | 40 | 498 | 0.080 | 0.896 (XGBoost + neighbours) | 0.372 (GAT) |
| 38 | 111 | 756 | 0.147 | 0.954 (XGBoost) | 0.439 (GAT) |
| 39 | 81 | 1183 | 0.068 | 0.955 (XGBoost) | 0.307 (Logistic regression) |
| 40 | 112 | 1211 | 0.092 | 0.777 (XGBoost + neighbours) | 0.284 (Logistic regression) |
| 41 | 116 | 1132 | 0.102 | 0.966 (XGBoost + neighbours) | 0.196 (Logistic regression) |
| 42 | 239 | 2154 | 0.111 | 0.894 (XGBoost + neighbours) | 0.436 (Logistic regression) |
| 43 | 24 | 1370 | 0.018 | 0.040 (GAT) | 0.018 (Logistic regression) |
| 44 | 24 | 1591 | 0.015 | 0.040 (Logistic regression) | 0.015 (GCN) |
| 45 | 5 | 1221 | 0.004 | 0.016 (GAT) | 0.007 (XGBoost) |
| 46 | 2 | 712 | 0.003 | 0.516 (Logistic regression) | 0.084 (XGBoost) |
| 47 | 22 | 846 | 0.026 | 0.069 (GraphSAGE) | 0.041 (GCN) |
| 48 | 36 | 471 | 0.076 | 0.376 (GAT) | 0.190 (XGBoost) |
| 49 | 56 | 476 | 0.118 | 0.346 (Logistic regression) | 0.071 (GraphSAGE) |
<!-- steps:end -->

AUPRC depends on the share of illicit transactions, so compare each step with
its random score. A step with few illicit transactions is noisy.

<!-- periods:start -->
| Model | AUPRC, steps 35-42 | AUPRC, steps 43-49 |
| --- | --- | --- |
| Logistic regression | 0.327 ± 0.000 | **0.048** ± 0.000 |
| XGBoost | 0.915 ± 0.002 | 0.034 ± 0.002 |
| XGBoost + neighbours | **0.919** ± 0.001 | 0.035 ± 0.002 |
| GCN | 0.585 ± 0.075 | 0.037 ± 0.002 |
| GraphSAGE | 0.652 ± 0.032 | 0.030 ± 0.001 |
| GAT | 0.499 ± 0.051 | 0.038 ± 0.003 |
| Random score | 0.092 | 0.025 |
<!-- periods:end -->

<!-- check:start -->
One check on the data, outside the benchmark: an XGBoost trained and tested on random folds inside steps 43-49 reaches an AUPRC of 0.893 ± 0.007, with 169 illicit transactions among 6,687. The same check inside steps 35-42 gives 0.971 ± 0.001.
<!-- check:end -->

The literature reports a drop to look for at time step 43. Weber et al. place
the closure of a dark market there and say that every method they tried does
poorly after it, even a random forest retrained at each step. The dataset does
not name the market or say which transactions belong to it, so this repo can
show the drop but cannot confirm its cause. A [2026 study](https://arxiv.org/abs/2604.19514)
reports the same collapse on this dataset.

The check above says something narrower. Illicit transactions after step 43 can
be told apart from licit ones, but not with what was learned before. Its random
folds mix time steps and may share addresses, so its score is optimistic. It is not
a benchmark result.

## What I learned

1. **The GNNs lose, and by a wide margin.** XGBoost on node features reaches a
   test AUPRC of 0.791. The best GNN, GraphSAGE, reaches 0.527. The GNNs also
   take longer to fit and vary more from seed to seed.
2. **Neighbour features add almost nothing here.** XGBoost goes from 0.791 to
   0.794. The published features already summarise the direct neighbours, so
   there is little left to add. This does not contradict GADBench: the
   baseline "without the graph" has seen part of the graph.
3. **What helps on validation can hurt later.** On the 20 transaction features,
   neighbour features raise the validation AUPRC of XGBoost from 0.713 to
   0.796, then lower the test AUPRC from 0.657 to 0.613. GraphSAGE shows the
   same pattern, but one side of it varies a lot between seeds (± 0.168). I
   have not found the reason. Edges do help GraphSAGE on the full features,
   from 0.436 to 0.527. They do not help GCN or GAT on the test set.
4. **Every model fails from step 43, and validation gives no warning.** XGBoost
   scores 0.989 on validation, 0.915 on steps 35-42 and 0.034 on steps 43-49,
   where a random score gets 0.025. The late transactions are not impossible to
   detect: a model that learns inside that period reaches 0.893. What the
   models learned from the past stopped working. This
   suggests that fresh labels would matter more than the choice of model.
5. **A temporal split is not enough.** The tests here keep the test window out
   of training, but most published features were computed with later data. On
   the 20 transaction features alone, XGBoost drops from 0.791 to 0.657. This
   gap mixes the leak with useful information, and I cannot separate them.

## Local setup

Python 3.13 with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ahmad-bensalah/GraphFraud-Bench.git
cd GraphFraud-Bench
uv sync --locked
uv run python -m gfb download   # Elliptic through PyG, then the same checks as a run
uv run python -m gfb run        # all models, 5 seeds, under an hour on 2 CPU cores
uv run python -m gfb report     # refresh the tables in this file
```

`scripts/download_elliptic.sh` runs the same download. The dataset is not in
this repository: PyG fetches it from `data.pyg.org` into `data/elliptic/`,
which git ignores.

| Command | What it does |
|---|---|
| `uv run python -m gfb run --model all --seeds 5` | The full benchmark. These are the defaults. |
| `uv run python -m gfb run --model xgb,sage --seeds 2` | Some models. Writes to `reports-partial/`. |
| `uv run python -m gfb run --data synthetic` | A small made-up graph, to try the code. Writes to `reports-synthetic/`. |
| `uv run python -m gfb stats` | The counts of nodes, edges and labels. |
| `uv run python -m gfb run --config my.toml` | Another settings file. |

Two full runs on the same machine, one of them from a fresh clone, gave
identical metrics. Another processor may change the last digits, and time and
memory will differ.

If the download is blocked, unzip the three `elliptic_txs_*.csv` files into
`data/elliptic/raw/`. On Linux, uv installs the default torch build, which
brings CUDA libraries that this project does not use.

## Configuration

`config.toml` holds the run settings. A command-line flag overrides it.

| Setting | Default | Purpose |
|---|---|---|
| `data.source` | `elliptic` | `synthetic` gives a small made-up graph with the same shape |
| `data.root` | `data/elliptic` | Where PyG stores the dataset |
| `run.models` | `all` | Model names separated by commas |
| `run.seeds` | `5` | Seeds per model |
| `run.out` | empty | Output folder; empty picks `reports/`, `reports-partial/` or `reports-synthetic/` |

| Variable | Purpose |
|---|---|
| `GFB_DATA_ROOT` | Overrides `data.root` |
| `GFB_CONFIG` | Another settings file instead of `config.toml` |

The time windows, the grids and the metrics are not settings. They define the
benchmark, so they live in the code. The project needs no key or token;
[`.env.example`](.env.example) lists the two variables. **Never commit `.env`.**

## Verification

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
uv run python -m gfb run --data synthetic --model all --seeds 2
```

The tests use a synthetic graph and need no download. Two of them read
`reports/metrics.json`: one checks that every README table equals what
`gfb report` would write, the other that every number in
[What I learned](#what-i-learned) appears in those tables.
[GitHub Actions](.github/workflows/ci.yml) runs the three commands above on
every push to `main` and every pull request, and keeps the synthetic run's
output as an artifact.

## Layout

| Path | Contents |
|---|---|
| [`gfb/cli.py`](gfb/cli.py) | `run`, `download`, `stats` and `report` |
| [`gfb/config.py`](gfb/config.py) | Reads `config.toml` and the environment |
| [`gfb/data.py`](gfb/data.py) | Loading, the time windows, the leakage guard, the counts |
| [`gfb/features.py`](gfb/features.py) | Neighbour features for XGBoost |
| [`gfb/models/`](gfb/models/) | The models and their grids |
| [`gfb/train.py`](gfb/train.py) | Grid, seeds, time and memory for one model |
| [`gfb/evaluate.py`](gfb/evaluate.py) | Metrics |
| [`gfb/diagnose.py`](gfb/diagnose.py) | The check inside steps 43-49, outside the benchmark |
| [`gfb/report.py`](gfb/report.py) | CSV files, the chart and the tables of this file |
| [`tests/`](tests/) | Split, leakage, features, metrics and README tables |
| [`reports/`](reports/) | `metrics.json`, the CSV files and the chart |
| [`config.toml`](config.toml) | Run settings |
| [`assets/src/`](assets/src/) | Sources of the two GIFs |

## Built with

Python 3.13, PyTorch 2.13, PyTorch Geometric 2.8.1, XGBoost 3.5, scikit-learn
1.10, SciPy, pandas, Matplotlib, pytest, ruff, uv and GitHub Actions.

## Limits

- One dataset. Nothing here says how the models rank on another graph.
- The published features contain later information, as described in
  [Data and split](#data-and-split). The results are comparable with each
  other, but they are not what a deployed model would reach.
- The paper gives the number of clean features but no index table. The 20
  columns used here are the first 21 local features minus the time step, which
  PyG drops.
- The same address can appear in several time steps, so test transactions are
  not fully independent of training ones.
- At most four settings per model. A longer search could change the ranking,
  most of all for the GNNs.
- Plain GCN, GraphSAGE and GAT only. No GNN designed for anomaly detection.
- The settings and the F1 threshold come from five time steps. If fraud
  changes after them, the threshold is off.
- Five seeds measure the randomness of training, not of the data.
- CPU only, full batch.

## Next steps

- One [RelBench](https://relbench.stanford.edu/) task, with the same rules on
  time.
- In-context baselines in the style of KumoRFM, which predict without being
  trained on the task.
- A split where no address appears on both sides, as Šafář et al. recommend.

## References

- Weber et al., [Anti-Money Laundering in Bitcoin](https://arxiv.org/abs/1908.02591), 2019. The dataset and the split.
- Tang et al., [GADBench](https://arxiv.org/abs/2306.12251), NeurIPS 2023. The metrics and the tree baselines.
- Šafář et al., [The enemy of reproducibility is opacity](https://doi.org/10.1016/j.fsidi.2026.302124), 2026. The leak in the features.
- Maganti, [When Graph Structure Becomes a Liability](https://arxiv.org/abs/2604.19514), 2026. A related comparison on Elliptic.

## License

[MIT](LICENSE). The Elliptic dataset has its own terms and is not included.
