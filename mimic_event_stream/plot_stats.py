"""Publication-quality figures for the MIMIC-IV vs EHRSHOT descriptive stats.

Consumes the JSON emitted by `descriptive_stats` (STATS_JSON=...) and renders,
via `pubfig` (Nature spec), three paper-ready panels:

  fig_visits_ecdf   — visits-per-patient ECDF (log x), MIMIC vs EHRSHOT
  fig_span_ecdf     — timeline-span-per-patient ECDF (log x, days)
  fig_role_mix      — role composition (% of events), grouped bars

Run:
    python -m mimic_event_stream.plot_stats [stats.json] [out_dir]
Only aggregate count arrays are read; no raw patient data is involved.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pubfig as pf

_SERIES = ["MIMIC-IV demo", "EHRSHOT"]
_PALETTE = ["#1f5fa8", "#d1671f"]  # blue / orange, colour-blind-safe, grey-robust


def _clamp_pos(xs: list[float]) -> np.ndarray:
    """Clamp to >=1 so values are plottable on a log axis (0-day spans -> 1)."""
    return np.array([max(float(x), 1.0) for x in xs], dtype=float)


def _logx(fig):
    fig.axes[0].set_xscale("log")
    return fig


def make_figures(bundle: dict, out_dir: str) -> list[str]:
    m = bundle["mimic"]
    e = bundle.get("ehrshot")
    written: list[str] = []

    def save(fig, name):
        paths = pf.batch_export(
            fig, f"{out_dir}/{name}", formats=("pdf", "png"),
            spec="nature", width="single", dpi=300,
        )
        written.extend(str(p) for p in paths)

    # 1) visits per patient (ECDF, log x)
    vals = [_clamp_pos(m["visits_per_patient"])]
    names = [_SERIES[0]]
    if e:
        vals.append(_clamp_pos(e["visits_per_patient"]))
        names.append(_SERIES[1])
    save(_logx(pf.ecdf(vals, series_names=names, color_palette=_PALETTE[: len(vals)],
                       x_label="Visits per patient", show_median=True)), "fig_visits_ecdf")

    # 2) timeline span per patient (ECDF, log x, days)
    vals = [_clamp_pos(m["span_days_per_patient"])]
    if e:
        vals.append(_clamp_pos(e["span_days_per_patient"]))
    save(_logx(pf.ecdf(vals, series_names=names, color_palette=_PALETTE[: len(vals)],
                       x_label="Timeline span per patient (days)", show_median=True)),
         "fig_span_ecdf")

    # 3) role composition (% of events), grouped bars: rows=roles, cols=datasets
    roles = ["condition", "action", "label"]
    cols = [m["role_pct"]]
    if e:
        cols.append(e["role_pct"])
    data = np.array([[c.get(r, 0.0) for c in cols] for r in roles])
    save(pf.bar(data, category_names=[r.capitalize() for r in roles],
                series_names=names, color_palette=_PALETTE[: len(cols)],
                x_label="Role", y_label="% of events"), "fig_role_mix")
    return written


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else "temp_stats.json"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "figures"
    import os
    os.makedirs(out_dir, exist_ok=True)
    with open(src) as fh:
        bundle = json.load(fh)
    for p in make_figures(bundle, out_dir):
        print("wrote", p)


if __name__ == "__main__":
    main()
