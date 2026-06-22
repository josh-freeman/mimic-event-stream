"""Feasibility probe: time-to-first-diagnosis Cox models on the event stream.

Question
--------
Diagnoses need a *date* for survival modelling. MIMIC `diagnoses_icd` has none
(100% untimestamped -> only discharge-anchored), so per-disease onset Cox cannot
come from MIMIC. EHRSHOT `condition_occurrence` carries a real (often date-only)
`start`, so it can. This module quantifies:

  - distinct diseases (diagnosis codes) in MIMIC vs EHRSHOT, and how many are
    *dated* and *modelable* (enough incident events);
  - for the top-K diseases, a Cox PH model (covariates: age at entry, sex):
    does it converge, and what is its cross-validated concordance (C-index)?

Design (EHRSHOT, sampled by patient_id %% K)
  entry t0   = patient's first non-person event
  birth/sex  = OMOP `person` rows (start = DOB; Gender/* code)
  disease D  : event=1 if first D occurrence is after t0 (incident),
               duration = days(firstD - t0); else censored at last event.
  prevalent (D at/before t0) patients are excluded from D's risk set.

Aggregate-only outputs; no raw patient rows. Networkless.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd

_CSV = os.environ.get("EHRSHOT_CSV", "")
_COLS = ["patient_id", "start", "code", "omop_table"]


def _load_sample(csv_path: str, k: int) -> pd.DataFrame:
    keep = []
    for ch in pd.read_csv(csv_path, usecols=_COLS, chunksize=500_000, low_memory=False):
        keep.append(ch[ch["patient_id"] % k == 0])
    df = pd.concat(keep, ignore_index=True)
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    return df.dropna(subset=["start"])


def build_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (baseline per-patient frame, condition first-dates, gender code map)."""
    person = df[df["omop_table"] == "person"]
    dob = person.groupby("patient_id")["start"].min().rename("dob")
    gcodes = person[person["code"].str.startswith("Gender/", na=False)]
    gender = gcodes.groupby("patient_id")["code"].first().rename("gender_code")

    clin = df[df["omop_table"] != "person"]
    t0 = clin.groupby("patient_id")["start"].min().rename("t0")
    last = clin.groupby("patient_id")["start"].max().rename("last")

    base = pd.concat([dob, gender, t0, last], axis=1).dropna(subset=["dob", "t0", "last"])
    base["age_entry"] = (base["t0"] - base["dob"]).dt.days / 365.25
    base = base[(base["age_entry"] >= 0) & (base["age_entry"] <= 120)]
    base["sex_female"] = base["gender_code"].fillna("").str.lower().str.contains("f").astype(int)

    cond = df[df["omop_table"] == "condition_occurrence"]
    first_dx = cond.groupby(["patient_id", "code"])["start"].min().rename("first_dx").reset_index()
    gmap = base["gender_code"].value_counts().to_dict()
    return base, first_dx, gmap


def _disease_frame(base: pd.DataFrame, first_dx: pd.DataFrame, code: str) -> pd.DataFrame:
    """Per-patient (duration_years, event, age_z, sex_female) for one disease."""
    dx = first_dx[first_dx["code"] == code].set_index("patient_id")["first_dx"]
    rows = base.join(dx, how="left")
    # exclude prevalent: diagnosed at or before entry
    prevalent = rows["first_dx"].notna() & (rows["first_dx"] <= rows["t0"])
    rows = rows[~prevalent].copy()
    rows["event"] = rows["first_dx"].notna().astype(int)
    end = rows["first_dx"].where(rows["event"] == 1, rows["last"])
    rows["duration"] = (end - rows["t0"]).dt.days / 365.25
    rows = rows[rows["duration"] > 0]
    return rows[["duration", "event", "age_entry", "sex_female"]]


def fit_cox(rows: pd.DataFrame, k_folds: int = 5) -> dict:
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index, k_fold_cross_validation

    d = rows.copy()
    d["age_z"] = (d["age_entry"] - d["age_entry"].mean()) / (d["age_entry"].std() or 1.0)
    d = d[["duration", "event", "age_z", "sex_female"]]
    out = {"n": len(d), "events": int(d["event"].sum()), "converged": False,
           "c_index": None, "c_cv": None, "hr_age": None, "hr_sex": None, "note": ""}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # convergence warnings -> failure
            cph = CoxPHFitter(penalizer=0.0)
            cph.fit(d, duration_col="duration", event_col="event")
        params = cph.params_
        if not np.all(np.isfinite(params.values)):
            out["note"] = "non-finite params"
            return out
        out["converged"] = True
        out["c_index"] = float(cph.concordance_index_)
        out["hr_age"] = float(np.exp(params.get("age_z", np.nan)))
        out["hr_sex"] = float(np.exp(params.get("sex_female", np.nan)))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = k_fold_cross_validation(
                    CoxPHFitter(penalizer=0.1), d, "duration", "event",
                    scoring_method="concordance_index", k=k_folds)
            out["c_cv"] = float(np.mean(scores))
        except Exception as exc:  # noqa: BLE001
            out["note"] = f"cv failed: {type(exc).__name__}"
    except Exception as exc:  # noqa: BLE001 - convergence / fit failure
        out["note"] = f"{type(exc).__name__}"
    return out


def run(csv_path: str, k: int = 10, top_k: int = 40, min_events: int = 25) -> dict:
    df = _load_sample(csv_path, k)
    base, first_dx, gmap = build_cohort(df)
    n_pts = len(base)

    # disease inventory (incident counts)
    inc = first_dx.merge(base[["t0"]], on="patient_id", how="inner")
    inc = inc[inc["first_dx"] > inc["t0"]]
    prevalence = inc.groupby("code")["patient_id"].nunique().sort_values(ascending=False)
    n_diseases = first_dx["code"].nunique()
    modelable = prevalence[prevalence >= min_events]

    results = []
    for code in modelable.head(top_k).index:
        r = _disease_frame(base, first_dx, code)
        if int(r["event"].sum()) < min_events:
            continue
        res = fit_cox(r)
        res["code"] = code
        results.append(res)

    conv = [r for r in results if r["converged"]]
    cvs = [r["c_cv"] for r in conv if r["c_cv"] is not None]
    summary = {
        "n_patients": n_pts,
        "gender_codes": gmap,
        "n_distinct_diseases": int(n_diseases),
        "n_dated_diseases": int(n_diseases),  # all condition_occurrence carry a start
        "n_modelable_ge_min_events": int(len(modelable)),
        "min_events": min_events,
        "n_models_attempted": len(results),
        "n_converged": len(conv),
        "c_cv_median": float(np.median(cvs)) if cvs else None,
        "c_cv_iqr": [float(np.percentile(cvs, 25)), float(np.percentile(cvs, 75))] if cvs else None,
        "c_insample_median": float(np.median([r["c_index"] for r in conv])) if conv else None,
        "results": sorted(results, key=lambda r: (r["c_cv"] or 0), reverse=True),
    }
    return summary


def main() -> None:
    if not _CSV or not os.path.exists(_CSV):
        print("set EHRSHOT_CSV to the licensed ehrshot.csv path")
        return
    k = int(os.environ.get("EHRSHOT_SAMPLE_K", "10"))
    summ = run(_CSV, k=k)
    print(json.dumps({k2: v for k2, v in summ.items() if k2 != "results"}, indent=2, default=str))
    print("\ntop diseases by CV C-index:")
    for r in summ["results"][:15]:
        print(f"  {r['code']:22} n={r['n']:5} ev={r['events']:4} conv={r['converged']!s:5} "
              f"C={r['c_index'] and round(r['c_index'],3)} Ccv={r['c_cv'] and round(r['c_cv'],3)} "
              f"HRage={r['hr_age'] and round(r['hr_age'],2)} HRsex={r['hr_sex'] and round(r['hr_sex'],2)} {r['note']}")
    out = os.environ.get("SURV_JSON")
    if out:
        json.dump(summ, open(out, "w"), default=str)
        print(f"\n[survival JSON -> {out}]")


if __name__ == "__main__":
    main()
