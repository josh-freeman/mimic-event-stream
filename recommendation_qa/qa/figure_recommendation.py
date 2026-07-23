"""Figure: the deterministic C1 recommendation-QA logic, drawn over the example cases.

Run: `python -m recommendation_qa.qa.figure_recommendation` -> figures/fig_reco_c1_reco.{png,pdf}

Panel A — the deterministic pipeline (case -> rule -> ground-truth answer -> QA item,
with the optional small-LLM paraphrase branch vs the stochastic big-agent path).
Panel B — case space: each example case placed by KDIGO severity (peak/baseline SCr)
and coloured by the rule's recommendation, with the eligibility + staging thresholds.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ..eligibility.c1_aki_rrt import kdigo_stage
from .examples import EXAMPLE_CASES
from .recommendation_qa import RecKey, recommend_rrt

_COLORS = {
    RecKey.INITIATE: "#c1121f",       # red — act now
    RecKey.DEFER: "#e09f3e",          # amber — watchful waiting
    RecKey.NOT_CANDIDATE: "#8d99ae",  # grey — out of cohort
}
_LABELS = {
    RecKey.INITIATE: "Initiate RRT now (A)",
    RecKey.DEFER: "Defer / medical mgmt (B)",
    RecKey.NOT_CANDIDATE: "Not a candidate (C)",
}


def _panel_a(ax) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("A  Deterministic recommendation-QA pipeline", loc="left", fontweight="bold")

    def box(x, y, w, h, text, fc, ec="#222", fs=8.5, tc="#111"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                                    linewidth=1.2, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)

    def arrow(x1, y1, x2, y2, color="#333", style="-|>"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=12, lw=1.3, color=color))

    box(0.3, 7.6, 3.2, 1.6, "Patient case\n(SCr trajectory, UO,\nK+/pH/BUN, ESRD)", "#edf2fb")
    box(3.9, 7.6, 3.4, 1.6, "Deterministic rule engine\nKDIGO stage + STARRT-AKI\nindication", "#dbe7ff")
    box(7.7, 7.6, 2.0, 1.6, "Ground-truth\nrecommendation\nA / B / C", "#cfe3cf")
    arrow(3.5, 8.4, 3.9, 8.4)
    arrow(7.3, 8.4, 7.7, 8.4)

    box(3.9, 4.9, 3.4, 1.5, "QA item (QAPair JSONL)\nvignette + question +\noptions + answer", "#cfe3cf")
    arrow(8.7, 7.6, 5.8, 6.4)            # answer -> qa item
    arrow(2.0, 7.6, 4.6, 6.4)            # case (template vignette) -> qa item

    box(0.3, 2.4, 3.2, 1.6, "Optional small LLM\n(temp 0, basic template)\nrewords vignette ONLY", "#fff3d6")
    arrow(3.5, 3.2, 3.9, 5.0, color="#b8860b")
    ax.text(0.3, 1.9, "graded fields never pass through a model", fontsize=7.5, style="italic", color="#555")

    box(6.0, 2.4, 3.6, 1.6, "vs big-agent generation\n(Gemini, temp 0.7)\nstochastic, non-reproducible",
        "#f3d6d6", ec="#a33")
    ax.text(7.8, 2.15, "what this replaces for graded QAs", fontsize=7.5, style="italic", color="#a33", ha="center")


def _panel_b(ax) -> None:
    ax.set_title("B  Recommendation over example case space", loc="left", fontweight="bold")
    # staging / eligibility threshold guides (peak/baseline ratio)
    for x, lab in [(1.5, "KDIGO 1 / elig. gate"), (2.0, "KDIGO 2"), (3.0, "KDIGO 3")]:
        ax.axvline(x, color="#bbb", ls="--", lw=0.9, zorder=0)
        ax.text(x, 1.04, lab, rotation=90, va="bottom", ha="right", fontsize=7, color="#888",
                transform=ax.get_xaxis_transform())

    seen = set()
    for i, (label, case) in enumerate(EXAMPLE_CASES):
        rec, _ = recommend_rrt(case)
        ratio = case.peak_scr / case.baseline_scr
        stage = int(kdigo_stage(case.baseline_scr, case.peak_scr, case.max_rise_48h,
                                list(case.hourly_uo_ml_kg_h)))
        # UO-driven cases have a low SCr ratio; nudge x to the true KDIGO stage so the
        # marker sits in its stage band (shows UO criterion, not just creatinine).
        x = ratio if case.hourly_uo_ml_kg_h == () else 3.2
        y = len(EXAMPLE_CASES) - i
        lab = _LABELS[rec] if rec not in seen else None
        seen.add(rec)
        ax.scatter([x], [y], s=170, color=_COLORS[rec], edgecolor="#222", linewidth=1.0,
                   zorder=3, label=lab)
        tag = case.case_id.replace("ex_", "")
        if case.is_esrd:
            tag += " (ESRD)"
        elif case.hourly_uo_ml_kg_h:
            tag += " (UO→KDIGO3)"
        ax.annotate(f"{tag}", (x, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8)
        ax.annotate(f"stage {stage}", (x, y), xytext=(-10, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=7, color="#555")

    ax.set_xlim(0.8, 4.2)
    ax.set_ylim(0.3, len(EXAMPLE_CASES) + 0.7)
    ax.set_yticks([])
    ax.set_xlabel("KDIGO severity  =  peak / baseline serum creatinine  (×)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=True, title="rule output")


def main() -> Path:
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    _panel_a(axa)
    _panel_b(axb)
    fig.suptitle("Deterministic QA generation for AKI-RRT recommendation testing (C1)",
                 fontsize=12, fontweight="bold", x=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_dir = Path(__file__).resolve().parents[2] / "figures"
    out_dir.mkdir(exist_ok=True)
    png = out_dir / "fig_reco_c1_reco.png"
    fig.savefig(png, dpi=200)
    fig.savefig(out_dir / "fig_reco_c1_reco.pdf")
    plt.close(fig)
    return png


if __name__ == "__main__":
    print("wrote", main())
