"""Command line: `python -m gfb run | download | stats | report`."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from gfb import report
from gfb.config import SOURCES, load_config
from gfb.data import describe, load
from gfb.diagnose import within_period
from gfb.models import VARIANTS

PACKAGES = ("torch", "torch_geometric", "xgboost", "scikit-learn", "numpy")


def _one(args: argparse.Namespace) -> None:
    """Run one model in this process and write its result to a file."""
    from gfb.train import run_variant

    result = run_variant(args.name, load(args.data, args.root), args.seeds)
    Path(args.file).write_text(json.dumps(result))


def _settings(args: argparse.Namespace) -> None:
    """Fill every flag left unset from config.toml (or GFB_CONFIG) and GFB_DATA_ROOT."""
    config = load_config(args.config)
    args.data = args.data or config["data"]["source"]
    args.root = args.root or config["data"]["root"]
    if "model" in args:
        args.model = args.model or config["run"]["models"]
        args.seeds = args.seeds or int(config["run"]["seeds"])
        args.out = args.out or config["run"]["out"]


def output_dir(data: str, model: str, out: str | None) -> Path:
    """Synthetic numbers never go to reports/, and a partial run never replaces a full one."""
    if out:
        return Path(out)
    if data == "synthetic":
        return Path("reports-synthetic")
    return Path("reports" if model == "all" else "reports-partial")


def _run(args: argparse.Namespace) -> None:
    _settings(args)
    names = list(VARIANTS) if args.model == "all" else args.model.split(",")
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown model {unknown}; choose from all, {', '.join(VARIANTS)}")
    out = output_dir(args.data, args.model, args.out)
    out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    graph = load(args.data, args.root)
    stats, within = describe(graph), within_period(graph, args.seeds)
    del graph
    models = {}
    for name in names:
        # One process per model, so that peak memory belongs to that model alone.
        file = out / f".{name}.json"
        command = [sys.executable, "-m", "gfb", "_one", name, str(file)]
        command += ["--seeds", str(args.seeds), "--data", args.data, "--root", str(args.root)]
        subprocess.run(command, check=True)
        models[name] = json.loads(file.read_text())
        file.unlink()
        s = models[name]["summary"]
        elapsed = time.perf_counter() - start
        print(
            f"{name:16s} AUPRC {s['auprc']['mean']:.3f} ± {s['auprc']['std']:.3f}  "
            f"Recall@K {s['recall_at_k']['mean']:.3f}  [{elapsed:.0f} s]",
            flush=True,
        )
    metrics = {
        "data": args.data,
        "seeds": args.seeds,
        "total_seconds": time.perf_counter() - start,
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "cpus": os.cpu_count(),
            **{p: version(p) for p in PACKAGES},
        },
        "dataset": stats,
        "within_period_check": within,
        "models": models,
    }
    report.write_results(metrics, out)
    print(f"Wrote {out}/metrics.json and the CSV files")


def _download(args: argparse.Namespace) -> None:
    """Download Elliptic through PyG, then run the same checks as a benchmark run."""
    _settings(args)
    graph = load("elliptic", args.root)
    edges = graph.edge_index.shape[1]
    print(f"Elliptic is in {args.root}: {len(graph.y):,} nodes, {edges:,} edges, checks passed")


def _stats(args: argparse.Namespace) -> None:
    _settings(args)
    stats = describe(load(args.data, args.root))
    stats.pop("per_step")
    print(json.dumps(stats, indent=2))


def _report(args: argparse.Namespace) -> None:
    report.update_readme(Path(args.out) / "metrics.json", Path("README.md"))
    print("README.md tables updated from metrics.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gfb", description=__doc__)
    commands = parser.add_subparsers(required=True)

    # Flags default to None, so that config.toml fills only what the command line leaves out.
    config = argparse.ArgumentParser(add_help=False)
    config.add_argument("--config", help="settings file (default: GFB_CONFIG or config.toml)")
    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("--data", choices=SOURCES, help="default from config.toml: elliptic")
    source.add_argument("--root", help="where PyG stores Elliptic (default: data/elliptic)")

    run = commands.add_parser("run", parents=[config, source], help="run the benchmark")
    run.add_argument("--model", help="all, or names separated by commas")
    run.add_argument("--seeds", type=int)
    run.add_argument("--out", help="default: reports/ for a full Elliptic run")
    run.set_defaults(func=_run)

    down = commands.add_parser("download", parents=[config], help="download and check Elliptic")
    down.add_argument("--root", help="where PyG stores Elliptic (default: data/elliptic)")
    down.set_defaults(func=_download)

    stats = commands.add_parser("stats", parents=[config, source], help="print the dataset counts")
    stats.set_defaults(func=_stats)

    rep = commands.add_parser("report", help="refresh the README tables")
    rep.add_argument("--out", default="reports")
    rep.set_defaults(func=_report)

    # Internal: `run` starts one of these per model. Every value is passed explicitly.
    one = commands.add_parser("_one")
    one.add_argument("name")
    one.add_argument("file")
    one.add_argument("--data", choices=SOURCES, required=True)
    one.add_argument("--root", required=True)
    one.add_argument("--seeds", type=int, required=True)
    one.set_defaults(func=_one)

    args = parser.parse_args(argv)
    args.func(args)
    return 0
