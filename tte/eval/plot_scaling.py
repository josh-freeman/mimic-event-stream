"""Plot the Qwen3 scaling curve from `scaling_summary.csv` (Session 4).

  python -m tte.eval.plot_scaling --summary tte/data/eval/scaling_summary.csv

Accuracy vs model size, one line per (mode, dataset, task, scope); the majority
baseline is drawn as a dashed floor. Figure → `tte/data/eval/scaling_curve.png`
(a figure derived from aggregates → commit-safe).
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
_SIZE_RE = re.compile(r"Qwen3-([0-9.]+)B", re.IGNORECASE)


def _size_b(model: str) -> float:
    m = _SIZE_RE.search(model)
    return float(m.group(1)) if m else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", default=str(_REPO / "tte" / "data" / "eval" / "scaling_summary.csv"))
    ap.add_argument("--out", default=str(_REPO / "tte" / "data" / "eval" / "scaling_curve.png"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.summary)))
    # series key -> list of (size, accuracy); baseline key -> value
    series: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    baselines: dict[tuple, float] = {}
    for r in rows:
        key = (r["mode"], r["dataset"], r["task_id"], r["scope"])
        size = _size_b(r["model"])
        series[key].append((size, float(r["accuracy"])))
        if r.get("majority_baseline") not in (None, ""):
            baselines[key] = float(r["majority_baseline"])

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, pts in sorted(series.items()):
        pts = sorted(pts)
        xs = [s for s, _ in pts]
        ys = [a for _, a in pts]
        label = "/".join(key)
        ax.plot(xs, ys, marker="o", label=label)
        if key in baselines:
            ax.axhline(baselines[key], ls="--", lw=0.6, alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("Qwen3 size (B params, log scale)")
    ax.set_ylabel("accuracy")
    ax.set_title("Qwen3 scaling on TTE bulk QAs (dashed = majority baseline)")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
