"""Figure: composition of the deterministic recommendation QA benchmark (Task 1 + Task 2).

Run: `python -m recommendation_qa.qa.figure_benchmark`  ->  figures/fig_reco_benchmark.{png,pdf}

Reads the two JSONL files under recommendation_qa/data/ (row-derived, gitignored) and plots
ONLY aggregate counts — the output figure is commit-safe.

Panel A — item counts per cohort × ground_truth_type (rule vs observed), Task 1.
Panel B — same for Task 2.
Panel C — answer-class balance per cohort×regime with the majority-class share
          (the eval's per-slice accuracy is read against this baseline).
Panel D — ID (mimic4) vs OOD (ehrshot) split.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO = Path(__file__).resolve().parents[2]
_DATA = _REPO / "tte" / "data"

_REGIME_COLOR = {"rule": "#2a6f97", "observed": "#e09f3e"}
_COHORT_ORDER = ["c1_aki_rrt", "c2_vasopressor", "c3_sepsis_fluid", "generic"]
_COHORT_LABEL = {
    "c1_aki_rrt": "C1 AKI-RRT", "c2_vasopressor": "C2 vasopressor",
    "c3_sepsis_fluid": "C3 fluid", "generic": "generic",
}


def _load(name: str) -> list[dict]:
    p = _DATA / name
    if not p.exists():
        return []
    return [json.loads(li) for li in p.read_text().splitlines() if li.strip()]


def _counts_panel(ax, items: list[dict], title: str) -> None:
    cohorts = [c for c in _COHORT_ORDER if any(it["cohort"] == c for it in items)]
    rule = [sum(1 for it in items if it["cohort"] == c and it["ground_truth_type"] == "rule") for c in cohorts]
    obs = [sum(1 for it in items if it["cohort"] == c and it["ground_truth_type"] == "observed") for c in cohorts]
    x = range(len(cohorts))
    ax.bar(x, rule, color=_REGIME_COLOR["rule"], label="rule", edgecolor="#222", linewidth=0.6)
    ax.bar(x, obs, bottom=rule, color=_REGIME_COLOR["observed"], label="observed", edgecolor="#222", linewidth=0.6)
    for i, (r, o) in enumerate(zip(rule, obs)):
        if r + o:
            ax.text(i, r + o + 0.5, str(r + o), ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels([_COHORT_LABEL[c] for c in cohorts], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("QA items")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


def _balance_panel(ax, items: list[dict], title: str) -> None:
    """Majority-class share per (cohort, regime) — the always-guess baseline."""
    strata = {}
    for it in items:
        strata.setdefault((it["cohort"], it["ground_truth_type"]), Counter())[it["correct_answer"]] += 1
    keys = sorted(strata, key=lambda k: (_COHORT_ORDER.index(k[0]) if k[0] in _COHORT_ORDER else 9, k[1]))
    shares = [max(strata[k].values()) / sum(strata[k].values()) for k in keys]
    labels = [f"{_COHORT_LABEL[c]}\n{r}" for c, r in keys]
    colors = [_REGIME_COLOR[r] for _c, r in keys]
    y = range(len(keys))
    ax.barh(list(y), shares, color=colors, edgecolor="#222", linewidth=0.6)
    ax.axvline(0.60, color="#c1121f", ls="--", lw=1.0)
    ax.text(0.60, len(keys) - 0.4, " 60% flag", color="#c1121f", fontsize=7, va="top")
    for i, (s, k) in enumerate(zip(shares, keys)):
        ax.text(s + 0.01, i, f"{s:.0%} (n={sum(strata[k].values())})", va="center", fontsize=7)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("majority-class share (always-guess baseline)")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


def _idood_panel(ax, t1: list[dict], t2: list[dict]) -> None:
    ds = Counter()
    for it in t1 + t2:
        ds[it["dataset"]] += 1
    order = ["mimic4", "ehrshot"]
    vals = [ds.get(d, 0) for d in order]
    colors = ["#457b9d", "#e76f51"]
    ax.bar(["MIMIC-IV\n(in-distribution)", "EHRSHOT\n(OOD)"], vals, color=colors, edgecolor="#222", linewidth=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("QA items (both tasks)")
    ax.set_title("D  Distribution split (ID vs OOD)", loc="left", fontweight="bold", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> Path:
    t1, t2 = _load("task1_test_recommendation.jsonl"), _load("task2_action_recommendation.jsonl")
    if not t1 and not t2:
        raise SystemExit("No QA JSONL found under recommendation_qa/data/ — run recommendation_qa.qa.generate_qa first.")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    _counts_panel(axes[0][0], t1, "A  Task 1 (test recommendation) — items per cohort")
    _counts_panel(axes[0][1], t2, "B  Task 2 (action recommendation) — items per cohort")
    _balance_panel(axes[1][0], t1 + t2, "C  Answer-class balance per cohort × regime")
    _idood_panel(axes[1][1], t1, t2)
    fig.suptitle(
        f"Deterministic recommendation QA benchmark — {len(t1)} Task-1 + {len(t2)} Task-2 items "
        f"(MIMIC-IV demo + EHRSHOT OOD)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_dir = _REPO / "figures"
    out_dir.mkdir(exist_ok=True)
    png = out_dir / "fig_reco_benchmark.png"
    fig.savefig(png, dpi=200)
    fig.savefig(out_dir / "fig_reco_benchmark.pdf")
    plt.close(fig)
    return png


if __name__ == "__main__":
    print("wrote", main())
