"""Command line: `python -m gfb run | stats | report`."""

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
from gfb.data import describe, load
from gfb.diagnose import within_period
from gfb.models import VARIANTS

PACKAGES = ("torch", "torch_geometric", "xgboost", "scikit-learn", "numpy")


def _one(args: argparse.Namespace) -> None:
    """Run one model in this process and write its result to a file."""
    from gfb.train import run_variant

    result = run_variant(args.name, load(args.data, args.root), args.seeds)
    Path(args.file).write_text(json.dumps(result))


def _run(args: argparse.Namespace) -> None:
    names = list(VARIANTS) if args.model == "all" else args.model.split(",")
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown model {unknown}; choose from all, {', '.join(VARIANTS)}")
    # Synthetic numbers never go to results/, and a partial run never replaces a full one.
    default = "results" if args.data == "elliptic" and args.model == "all" else "results-partial"
    out = Path(args.out or ("results-synthetic" if args.data == "synthetic" else default))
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


def _stats(args: argparse.Namespace) -> None:
    stats = describe(load(args.data, args.root))
    stats.pop("per_step")
    print(json.dumps(stats, indent=2))


def _report(args: argparse.Namespace) -> None:
    report.update_readme(Path(args.out) / "metrics.json", Path("README.md"))
    print("README.md tables updated from metrics.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gfb", description=__doc__)
    commands = parser.add_subparsers(required=True)

    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("--data", choices=("elliptic", "synthetic"), default="elliptic")
    source.add_argument("--root", default="data/elliptic", help="where PyG stores Elliptic")

    run = commands.add_parser("run", parents=[source], help="run the benchmark")
    run.add_argument("--model", default="all", help="all, or names separated by commas")
    run.add_argument("--seeds", type=int, default=5)
    run.add_argument("--out", help="default: results/ for a full Elliptic run")
    run.set_defaults(func=_run)

    stats = commands.add_parser("stats", parents=[source], help="print the dataset counts")
    stats.set_defaults(func=_stats)

    rep = commands.add_parser("report", help="refresh the README tables")
    rep.add_argument("--out", default="results")
    rep.set_defaults(func=_report)

    one = commands.add_parser("_one", parents=[source])
    one.add_argument("name")
    one.add_argument("file")
    one.add_argument("--seeds", type=int, required=True)
    one.set_defaults(func=_one)

    args = parser.parse_args(argv)
    args.func(args)
    return 0
