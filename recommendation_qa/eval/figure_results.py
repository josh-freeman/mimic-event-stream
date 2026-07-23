"""Figure: Qwen3-8B accuracy on the recommendation QA benchmark, sliced by the first-class axes.

Run: `python -m recommendation_qa.eval.figure_results [--eval-dir recommendation_qa/data/eval]`
  ->  figures/fig_reco_eval.{png,pdf}

Consumes the per-item predictions (`predictions_<mode>.jsonl`, gitignored) written
by run_eval.py and plots ONLY aggregate accuracies (the output figure is
commit-safe). Panels:
  A — overall accuracy, thinking vs non-thinking, with the majority-class baseline.
  B — accuracy by cohort × mode.
  C — accuracy by ground_truth_type (rule vs observed) × mode — a first-class axis.
  D — accuracy by dataset (mimic4 = ID vs ehrshot = OOD) × mode — a first-class axis.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = Path(__file__).resolve().parents[2]
_MODE_COLOR = {"nonthinking": "#457b9d", "thinking": "#e07a5f"}
_MODE_LABEL = {"nonthinking": "non-thinking", "thinking": "thinking"}


def _load_predictions(eval_dir: Path) -> list[dict]:
    recs: list[dict] = []
    for p in sorted(eval_dir.glob("predictions_*.jsonl")):
        recs.extend(json.loads(li) for li in p.read_text().splitlines() if li.strip())
    return recs


def _acc(recs: list[dict]) -> tuple[float, int]:
    if not recs:
        return 0.0, 0
    n = len(recs)
    return sum(1 for r in recs if r.get("is_correct")) / n, n


def _majority_baseline(recs: list[dict]) -> float:
    """Best always-guess accuracy = share of the most common gold letter."""
    if not recs:
        return 0.0
    gold = Counter(r.get("correct") for r in recs)
    return max(gold.values()) / len(recs)


def _grouped_bar(ax, recs, key, title, order=None):
    modes = sorted({r["mode"] for r in recs})
    groups = sorted({r.get(key) for r in recs}, key=lambda g: (order.index(g) if order and g in order else 99, str(g)))
    width = 0.8 / max(len(modes), 1)
    for mi, mode in enumerate(modes):
        accs, ns = [], []
        for g in groups:
            sub = [r for r in recs if r["mode"] == mode and r.get(key) == g]
            a, n = _acc(sub)
            accs.append(a)
            ns.append(n)
        xs = [i + mi * width for i in range(len(groups))]
        bars = ax.bar(xs, accs, width=width, color=_MODE_COLOR.get(mode, "#888"),
                      label=_MODE_LABEL.get(mode, mode), edgecolor="#222", linewidth=0.6)
        for x, a, n in zip(xs, accs, ns):
            ax.text(x, a + 0.02, f"{a:.0%}\n(n={n})", ha="center", va="bottom", fontsize=6.5)
    # majority baseline per group (mode-independent gold)
    for i, g in enumerate(groups):
        base = _majority_baseline([r for r in recs if r.get(key) == g and r["mode"] == modes[0]])
        ax.plot([i - 0.1, i + 0.8 * len(modes) - width + 0.1], [base, base],
                color="#c1121f", ls="--", lw=1.0, zorder=5)
    ax.set_xticks([i + width * (len(modes) - 1) / 2 for i in range(len(groups))])
    ax.set_xticklabels([str(g) for g in groups], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("accuracy")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)


def _overall_panel(ax, recs):
    modes = sorted({r["mode"] for r in recs})
    accs, ns = [], []
    for m in modes:
        a, n = _acc([r for r in recs if r["mode"] == m])
        accs.append(a)
        ns.append(n)
    xs = range(len(modes))
    ax.bar(xs, accs, color=[_MODE_COLOR.get(m, "#888") for m in modes], edgecolor="#222", linewidth=0.6, width=0.6)
    for x, a, n in zip(xs, accs, ns):
        ax.text(x, a + 0.02, f"{a:.1%}\n(n={n})", ha="center", va="bottom", fontsize=8, fontweight="bold")
    base = _majority_baseline([r for r in recs if r["mode"] == modes[0]]) if modes else 0.0
    ax.axhline(base, color="#c1121f", ls="--", lw=1.0)
    ax.text(len(modes) - 0.5, base + 0.01, f"majority baseline {base:.0%}", color="#c1121f", fontsize=7, ha="right")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([_MODE_LABEL.get(m, m) for m in modes], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("accuracy")
    ax.set_title("A  Overall accuracy by mode", loc="left", fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", default=str(_REPO / "tte" / "data" / "eval"))
    args = ap.parse_args()
    recs = _load_predictions(Path(args.eval_dir))
    if not recs:
        raise SystemExit(f"No predictions_*.jsonl in {args.eval_dir} — run run_eval.py first.")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    _overall_panel(axes[0][0], recs)
    _grouped_bar(axes[0][1], recs, "cohort", "B  Accuracy by cohort",
                 order=["c1_aki_rrt", "c2_vasopressor", "c3_sepsis_fluid", "generic"])
    _grouped_bar(axes[1][0], recs, "ground_truth_type", "C  Accuracy by ground truth (rule vs observed)",
                 order=["rule", "observed"])
    _grouped_bar(axes[1][1], recs, "dataset", "D  Accuracy by dataset (ID vs OOD)",
                 order=["mimic4", "ehrshot"])
    n_modes = len({r["mode"] for r in recs})
    fig.suptitle(f"Qwen3-8B on the deterministic recommendation QA benchmark ({len(recs)//max(n_modes,1)} items × {n_modes} modes)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_dir = _REPO / "figures"
    out_dir.mkdir(exist_ok=True)
    png = out_dir / "fig_reco_eval.png"
    fig.savefig(png, dpi=200)
    fig.savefig(out_dir / "fig_reco_eval.pdf")
    plt.close(fig)
    return png


if __name__ == "__main__":
    print("wrote", main())
