"""F-2b helper: enumerate candidate chart<->lab synonym pairs from the data.

A residual echo (F-2b) is a Labs-category `chartevents` item that duplicates a
`labevents` value at the same minute but whose name the exact-token matcher
(`dedup.analyte_token`) cannot equate (e.g. HCO3 vs Bicarbonate). This tool ranks
candidate (chart_itemid -> lab_itemid) pairs by how often they co-occur at the
same minute and how often their values AGREE — high agreement = strong evidence
the two itemids are the same measurement.

It does NOT change the stream. Output is a data-safe CSV of itemid/label pairs +
aggregate counts (no patient rows) for human/clinician approval. The approved
subset becomes the curated crosswalk consumed by the dedup pass.

    python -m mimic_event_stream.synonym_candidates --out chart_lab_synonyms_candidates.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .dedup import analyte_token
from .loaders import DemoLoader


def enumerate_candidates(
    loader: DemoLoader, min_cooccur: int = 15, min_match_rate: float = 0.85
) -> list[dict[str, object]]:
    """Ranked candidate synonym pairs (token-mismatch, high value-agreement)."""
    labs_ids = {int(i) for i in loader.d_items.index[loader.d_items["category"] == "Labs"]}
    ce = loader.chartevents
    ce = ce[ce["itemid"].isin(labs_ids) & ce["charttime"].notna() & ce["valuenum"].notna()]
    le = loader.labevents
    le = le[le["charttime"].notna() & le["valuenum"].notna()]

    cooccur: dict[tuple[int, int], int] = defaultdict(int)
    vmatch: dict[tuple[int, int], int] = defaultdict(int)
    for sid in loader.subject_ids:
        c = ce[ce["subject_id"] == sid]
        lab = le[le["subject_id"] == sid]
        if c.empty or lab.empty:
            continue
        lab_by_min: dict[pd.Timestamp, list[tuple[int, float]]] = defaultdict(list)
        for m, iid, v in zip(
            pd.to_datetime(lab["charttime"]).dt.floor("min"), lab["itemid"], lab["valuenum"]
        ):
            lab_by_min[m].append((int(iid), float(v)))
        for m, iid, v in zip(
            pd.to_datetime(c["charttime"]).dt.floor("min"), c["itemid"], c["valuenum"]
        ):
            for lid, lv in lab_by_min.get(m, ()):
                cooccur[(int(iid), lid)] += 1
                if abs(float(v) - lv) < 1e-6:
                    vmatch[(int(iid), lid)] += 1

    ce_name = {int(i): str(loader.d_items.loc[i, "label"]) for i in labs_ids if i in loader.d_items.index}
    lab_name = {int(i): str(loader.d_labitems.loc[i, "label"]) for i in loader.d_labitems.index}
    rows: list[dict[str, object]] = []
    for (cid, lid), n in cooccur.items():
        cl, ll = ce_name.get(cid, str(cid)), lab_name.get(lid, str(lid))
        if analyte_token(cl) == analyte_token(ll):
            continue  # already deduped by exact-name
        rate = vmatch[(cid, lid)] / n
        if n >= min_cooccur and rate >= min_match_rate:
            rows.append({
                "chart_itemid": cid, "chart_label": cl,
                "lab_itemid": lid, "lab_label": ll,
                "cooccur": n, "value_match": vmatch[(cid, lid)],
                "match_rate": round(rate, 4), "approved": "",
            })
    rows.sort(key=lambda r: -r["cooccur"])  # type: ignore[index,arg-type]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="enumerate chart<->lab synonym candidates (F-2b)")
    ap.add_argument("--out", default="chart_lab_synonyms_candidates.csv")
    ap.add_argument("--min-cooccur", type=int, default=15)
    ap.add_argument("--min-match-rate", type=float, default=0.85)
    args = ap.parse_args()
    rows = enumerate_candidates(DemoLoader(profile=None), args.min_cooccur, args.min_match_rate)
    out = Path(args.out)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} candidate synonym pairs -> {out}")


if __name__ == "__main__":
    main()
