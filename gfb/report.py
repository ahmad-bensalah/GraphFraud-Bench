"""Write metrics.json, the CSV files and the plot, and fill the README tables from them."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from gfb.evaluate import METRICS, PERIODS, REVIEW_BUDGET
from gfb.models import MAIN, VARIANTS

INK, MUTED, GRID, CONTEXT, HUE = "#191919", "#666666", "#E6E6E6", "#C9C9C9", "#257DE0"


def step_frame(metrics: dict) -> pd.DataFrame:
    rows = [{"model": k, **r} for k, m in metrics["models"].items() for r in m["per_step"]]
    frame = pd.DataFrame(rows)
    keys = ["model", "time_step", "labelled", "illicit"]
    scores = frame.astype({m: float for m in ("auprc", "auroc", "f1")})
    grouped = scores.groupby(keys, sort=False)[["auprc", "auroc", "f1"]].agg(["mean", "std"])
    grouped.columns = ["_".join(c) for c in grouped.columns]
    return grouped.reset_index()


def write_results(metrics: dict, out: Path) -> None:
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    summary, runs = [], []
    for name, m in metrics["models"].items():
        row = {"model": name, "group": m["group"], "peak_memory_mb": m["peak_memory_mb"]}
        for key, v in m["summary"].items():
            row |= {f"{key}_mean": v["mean"], f"{key}_std": v["std"]}
        summary.append(row)
        runs += [{"model": name, **r} for r in m["runs"]]
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(runs).to_csv(out / "per_seed.csv", index=False)
    steps = step_frame(metrics)
    steps.to_csv(out / "per_step.csv", index=False)
    pd.DataFrame(metrics["dataset"]["per_step"]).to_csv(out / "dataset_per_step.csv", index=False)
    plot_steps(metrics, steps, out / "auprc_per_step.png")


def plot_steps(metrics: dict, steps: pd.DataFrame, path: Path) -> None:
    """One panel per model: this model in blue, the others in grey, prevalence dashed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in MAIN if n in metrics["models"]]
    if not names:
        return
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True, dpi=160)
    lines = {n: steps[steps.model == n] for n in names}
    for ax, name in zip(axes.flat, names, strict=False):
        for other in names:
            if other != name:
                ax.plot(lines[other].time_step, lines[other].auprc_mean, color=CONTEXT, lw=1)
        s = lines[name]
        ax.plot(s.time_step, s.illicit / s.labelled, color=MUTED, lw=1.5, ls=(0, (4, 3)))
        ax.fill_between(
            s.time_step,
            s.auprc_mean - s.auprc_std.fillna(0),
            s.auprc_mean + s.auprc_std.fillna(0),
            color=HUE,
            alpha=0.15,
            lw=0,
        )
        ax.plot(s.time_step, s.auprc_mean, color=HUE, lw=2, marker="o", ms=4)
        ax.set_title(VARIANTS[name].label, loc="left", color=INK, fontsize=11, weight="bold")
        ax.set_ylim(0, 1.03)
        ax.set_xticks([35, 37, 39, 41, 43, 45, 47, 49])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes.flat[len(names) :]:
        ax.set_visible(False)
    fig.supxlabel("Test time step", color=MUTED, fontsize=10)
    fig.supylabel("AUPRC of the illicit class", color=MUTED, fontsize=10)
    fig.suptitle(
        "Test AUPRC per time step. Blue: this model (band: ± 1 std over seeds). "
        "Grey: the other five. Dashed: a random score.",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def _cell(v: dict, best: bool, digits: int = 3) -> str:
    mean = f"{v['mean']:.{digits}f}"
    return f"{f'**{mean}**' if best else mean} ± {v['std']:.{digits}f}"


def results_table(metrics: dict) -> str:
    keys = [*METRICS, f"hits_at_{REVIEW_BUDGET}"]
    models = {n: metrics["models"][n] for n in MAIN}
    shown = {k: 1 if k.startswith("hits") else 3 for k in keys}
    best = {k: max(round(m["summary"][k]["mean"], shown[k]) for m in models.values()) for k in keys}
    rows = [
        [m["label"]]
        + [
            _cell(m["summary"][k], round(m["summary"][k]["mean"], shown[k]) == best[k], shown[k])
            for k in keys
        ]
        for m in models.values()
    ]
    head = [
        "Model",
        "AUROC",
        "AUPRC",
        "Recall@K",
        "F1 (illicit)",
        f"Illicit in top {REVIEW_BUDGET}",
    ]
    return _table(head, rows)


def ablation_table(metrics: dict) -> str:
    m = metrics["models"]

    def pair(label: str, with_: str, without: str) -> list[str]:
        a, b = m[with_]["summary"], m[without]["summary"]
        row = [label]
        for key in ("val_auprc", "auprc"):
            row += [_cell(a[key], False), _cell(b[key], False)]
            gap = round(a[key]["mean"] - b[key]["mean"], 3)
            row.append(f"{gap:+.3f}" if gap else "0.000")
        return row

    rows = [
        pair("GCN", "gcn", "gcn_noedge"),
        pair("GraphSAGE", "sage", "sage_noedge"),
        pair("GAT", "gat", "gat_noedge"),
        pair("XGBoost", "xgb_graph", "xgb"),
        pair("GraphSAGE, 20 transaction features", "sage_tx", "sage_noedge_tx"),
        pair("XGBoost, 20 transaction features", "xgb_graph_tx", "xgb_tx"),
    ]
    head = ["Model"]
    for part in ("Validation", "Test"):
        head += [f"{part}, with graph", f"{part}, without", "Difference"]
    return _table(head, rows)


def periods_table(metrics: dict) -> str:
    models = {n: metrics["models"][n]["summary"] for n in MAIN}
    keys = ("auprc_before", "auprc_after")
    best = {k: max(round(s[k]["mean"], 3) for s in models.values()) for k in keys}
    rows = [
        [VARIANTS[n].label] + [_cell(s[k], round(s[k]["mean"], 3) == best[k]) for k in keys]
        for n, s in models.items()
    ]
    check = metrics["within_period_check"]
    rows.append(["Random score"] + [f"{check[p]['random_score']:.3f}" for p in PERIODS])
    return _table(["Model", "AUPRC, steps 35-42", "AUPRC, steps 43-49"], rows)


def check_text(metrics: dict) -> str:
    before, after = (metrics["within_period_check"][p] for p in PERIODS)
    return (
        "One check on the data, outside the benchmark: an XGBoost trained and tested on random "
        f"folds inside steps 43-49 reaches an AUPRC of {after['auprc']['mean']:.3f} ± "
        f"{after['auprc']['std']:.3f}, with {after['illicit']} illicit transactions among "
        f"{after['labelled']:,}. The same check inside steps 35-42 gives "
        f"{before['auprc']['mean']:.3f} ± {before['auprc']['std']:.3f}."
    )


def cost_table(metrics: dict) -> str:
    rows = []
    for n in MAIN:
        m = metrics["models"][n]
        s = m["summary"]
        rows.append(
            [
                m["label"],
                f"{s['fit_seconds']['mean']:.1f} ± {s['fit_seconds']['std']:.1f} s",
                f"{s['score_seconds']['mean']:.2f} s",
                f"{m['peak_memory_mb'] / 1024:.2f} GB",
                ", ".join(f"{k}={v}" for k, v in m["settings"].items()),
            ]
        )
    head = ["Model", "One fit", "Score the test set", "Peak memory", "Chosen on validation"]
    return _table(head, rows)


def split_table(metrics: dict) -> str:
    rows = []
    for name, w in metrics["dataset"]["windows"].items():
        rows.append(
            [name, f"{w['steps'][0]}-{w['steps'][1]}"]
            + [f"{w[k]:,}" for k in ("nodes", "edges", "illicit", "licit", "unknown")]
            + [f"{100 * w['illicit_share_of_labelled']:.1f} %"]
        )
    head = ["Window", "Time steps", "Nodes", "Edges", "Illicit", "Licit", "Unknown"]
    return _table([*head, "Illicit among labelled"], rows)


def story(metrics: dict) -> str:
    """The opening example, in words, from the "top 500" column."""
    key = f"hits_at_{REVIEW_BUDGET}"
    test = metrics["dataset"]["windows"]["test"]
    models = {VARIANTS[n].label: metrics["models"][n]["summary"][key]["mean"] for n in MAIN}
    ranked = sorted(models.items(), key=lambda kv: -kv[1])
    labelled = test["illicit"] + test["licit"]
    chance = REVIEW_BUDGET * test["illicit_share_of_labelled"]
    finds = ", ".join(f"{label} {hits:.0f}" for label, hits in ranked)
    return (
        f"The test period holds {labelled:,} labelled transactions, and {test['illicit']:,} of "
        f"them are illicit. Picking {REVIEW_BUDGET} at random would find about {chance:.0f}. "
        f"Illicit transactions among each model's top {REVIEW_BUDGET}, mean over "
        f"{metrics['seeds']} seeds: {finds}."
    )


def steps_table(metrics: dict) -> str:
    frame = step_frame(metrics)
    frame = frame[frame.model.isin(MAIN)]
    rows = []
    for t, g in frame.groupby("time_step"):
        illicit, labelled = int(g.illicit.iloc[0]), int(g.labelled.iloc[0])
        if g.auprc_mean.isna().all():
            best = worst = "undefined"
        else:
            hi, lo = g.loc[g.auprc_mean.idxmax()], g.loc[g.auprc_mean.idxmin()]
            best = f"{hi.auprc_mean:.3f} ({VARIANTS[hi.model].label})"
            worst = f"{lo.auprc_mean:.3f} ({VARIANTS[lo.model].label})"
        rows.append([str(t), str(illicit), str(labelled), f"{illicit / labelled:.3f}", best, worst])
    head = ["Time step", "Illicit", "Labelled", "Random score", "Best AUPRC", "Worst AUPRC"]
    return _table(head, rows)


def figure(metrics: dict) -> str:
    return (
        '<p align="center">\n'
        '  <img src="results/auprc_per_step.png" alt="Six line charts, one per model, of the test '
        "AUPRC at time steps 35 to 49. Each chart shows its model in blue, the other five in grey "
        'and the score of a random ranking as a dashed line. The table below has the values." '
        'width="900">\n'
        "</p>"
    )


TABLES = {
    "story": story,
    "figure": figure,
    "steps": steps_table,
    "periods": periods_table,
    "check": check_text,
    "results": results_table,
    "ablation": ablation_table,
    "cost": cost_table,
    "split": split_table,
}


def fill(text: str, metrics: dict) -> str:
    """Replace what sits between <!-- name:start --> and <!-- name:end -->."""
    for name, build in TABLES.items():
        pattern = rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)"
        table = build(metrics)
        text, n = re.subn(pattern, lambda m, t=table: f"{m[1]}{t}\n{m[2]}", text, flags=re.S)
        if n != 1:
            raise ValueError(f"README needs exactly one '{name}' block")
    return text


def update_readme(metrics_path: Path, readme: Path) -> None:
    metrics = json.loads(metrics_path.read_text())
    if metrics["data"] != "elliptic":
        raise SystemExit("refusing to put synthetic numbers in the README")
    readme.write_text(fill(readme.read_text(), metrics))
