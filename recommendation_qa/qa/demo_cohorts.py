"""Demo-driven cohort extraction → deterministic Task-1/Task-2 QA items.

Reads the MIMIC-IV **demo** (full MIMIC is permission-locked, see FINDINGS_RECOMMENDATION §1),
builds each subject's role-tagged stream (the substrate), locates each cohort's
time-zero (t0), and emits rule + observed QA items. The vignette is rendered from
stream events with `event_time <= t0` ONLY (leakage guard, CONVENTIONS §3); the
observed answer is the first cohort-relevant event with `event_time > t0`.

De-identification: case ids are sequential surrogate tokens per cohort (sorted by
subject/stay), never raw MIMIC ids in the vignette prose. Row-derived JSONL is
written under the gitignored `recommendation_qa/data/` by the caller.

Scope note (honest): on the 100-patient demo the observed tracks are thin for the
rare cohorts (7 RRT stays). Counts are reported in the manifest; the same code
runs unchanged on full MIMIC once access is granted (one env-var swap).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from ..eligibility.c1_aki_rrt import AKIStage, kdigo_creatinine_stage
from ..eligibility.c2_vasopressor import (
    VASOPRESSOR_ITEMIDS,
    C2Case,
    VasoStart,
    first_line_agent,
    suspected_infection,
)
from ..eligibility.c3_sepsis_fluid import CRYSTALLOID_ITEMIDS, C3Case
from ..qa.recommendation_qa import C1Case
from .task1_test_recommendation import build_test_reco_qa
from .task2_action_recommendation import (
    build_action_reco_qa,
    rule_key_c1,
    rule_key_c2,
    rule_key_c3,
)
from .test_vocab import cohort_vocab, itemid_to_test_key

logger = logging.getLogger(__name__)

# --- itemids (verified in PHENOTYPE_INVENTORY) ---
_CREATININE = 50912
_LACTATE = 50813
_POTASSIUM = {50971, 50822}
_PH = 50820
_BUN = 51006
_MAP_ITEMS = {220052, 220181}  # arterial mean, NIBP mean
# Small vital-sign whitelist for the vignette (chartevents) — avoids dumping the
# full ~26k-row chartevents timeline; keeps the vignette clinically legible + fast.
_VITAL_ITEMS = {
    220045: "Heart rate", 220052: "MAP (arterial)", 220181: "MAP (NIBP)",
    220050: "SBP (arterial)", 220179: "SBP (NIBP)", 220210: "Respiratory rate",
    220277: "SpO2", 223761: "Temperature (F)", 223762: "Temperature (C)",
}
_VIGNETTE_WINDOW_H = 48.0
_VIGNETTE_MAX_LINES = 18


def _lab_series(loader, subject_id: int, itemid: int) -> pd.DataFrame:
    df = loader.labevents
    df = df[(df["subject_id"] == subject_id) & (df["itemid"] == itemid) & df["charttime"].notna()]
    return df.sort_values("charttime")


def _latest_value_before(df: pd.DataFrame, t0: datetime, timecol: str = "charttime") -> float | None:
    sub = df[df[timecol] <= t0]
    if sub.empty:
        return None
    v = sub.iloc[-1].get("valuenum")
    try:
        return float(v) if pd.notna(v) else None
    except (TypeError, ValueError):
        return None


def render_vignette(loader, subject_id: int, t0: datetime, header: str,
                    max_lines: int = _VIGNETTE_MAX_LINES) -> str:
    """Compact role-tagged history with event_time <= t0 (leakage-safe, fast).

    Renders the clinically-relevant events (labs [C], vitals [C], inputs [A],
    urine output [C]) in a 48 h window strictly at/before t0, drawn from the same
    tables the stream extractors use — a windowed view of the stream substrate,
    without materialising the full ~26k-row chartevents timeline. Deterministic:
    events are time-sorted; the last `max_lines` are kept. The <=t0 filter IS the
    leakage guard (CONVENTIONS §3): nothing after the decision point can appear.
    """
    lo = t0 - timedelta(hours=_VIGNETTE_WINDOW_H)
    rows: list[tuple[datetime, str]] = []

    def _win(df, tcol):
        return df[(df["subject_id"] == subject_id) & df[tcol].notna()
                  & (df[tcol] <= t0) & (df[tcol] >= lo)]

    le = _win(loader.labevents, "charttime")
    for _, r in le.iterrows():
        nm = _safe_name(loader.d_labitems, r["itemid"])
        rows.append((r["charttime"], f"[C] {nm}: {_val(r)}"))
    oe = _win(loader.outputevents, "charttime")
    for _, r in oe.iterrows():
        nm = _safe_name(loader.d_items, r["itemid"])
        rows.append((r["charttime"], f"[C] {nm}: {r.get('value')}"))
    ce = loader.chartevents
    ce = ce[(ce["subject_id"] == subject_id) & ce["itemid"].isin(_VITAL_ITEMS)
            & ce["charttime"].notna() & (ce["charttime"] <= t0) & (ce["charttime"] >= lo)]
    for _, r in ce.iterrows():
        rows.append((r["charttime"], f"[C] {_VITAL_ITEMS[int(r['itemid'])]}: {_val(r)}"))
    ie = _win(loader.inputevents, "starttime")
    for _, r in ie.iterrows():
        nm = _safe_name(loader.d_items, r["itemid"])
        amt = r.get("amount")
        amt_s = f" {amt} {r.get('amountuom')}" if pd.notna(amt) else ""
        rows.append((r["starttime"], f"[A] Input {nm}{amt_s}"))

    rows.sort(key=lambda x: x[0])
    body = "\n".join(t for _, t in rows[-max_lines:]) if rows else "(no recent events in window)"
    return f"{header}\nRecent role-tagged timeline (<= decision point):\n{body}"


def _safe_name(dim, itemid) -> str:
    try:
        return str(dim.loc[int(itemid), "label"])
    except (KeyError, ValueError, TypeError):
        return f"item:{itemid}"


def _val(r) -> str:
    vn = r.get("valuenum")
    if pd.notna(vn):
        uom = r.get("valueuom")
        return f"{vn}{(' ' + str(uom)) if pd.notna(uom) else ''}"
    v = r.get("value")
    return "" if pd.isna(v) else str(v)


def _next_lab_test_key(loader, subject_id: int, t0: datetime, cohort: str) -> tuple[str, int] | None:
    """First lab (in the cohort test vocab) resulted strictly after t0 → (key, itemid)."""
    rev = itemid_to_test_key(cohort)
    if not rev:
        rev = itemid_to_test_key("generic")
    df = loader.labevents
    df = df[(df["subject_id"] == subject_id) & df["charttime"].notna() & (df["charttime"] > t0)]
    df = df[df["itemid"].isin(rev.keys())].sort_values("charttime")
    if df.empty:
        return None
    iid = int(df.iloc[0]["itemid"])
    return rev[iid], iid


# --------------------------------------------------------------------------- #
@dataclass
class ItemBundle:
    task1: list[dict]
    task2: list[dict]


def generate_demo_items(loader, max_per_cohort_regime: int = 60) -> ItemBundle:
    """Build Task-1 and Task-2 items for all demo subjects across C1/C2/C3 + generic.

    Deterministic: subjects iterated in sorted order, surrogate ids assigned in
    sequence, majority answer classes down-sampled by a stable rule (cap per
    cohort×regime). Returns the two item lists (caller writes JSONL/manifest).
    """
    subjects = sorted(loader.subject_ids)
    icu = loader.icustays
    t1: list[dict] = []
    t2: list[dict] = []
    counters: dict[tuple, int] = {}

    def _cap(cohort: str, regime: str) -> bool:
        k = (cohort, regime)
        counters[k] = counters.get(k, 0) + 1
        return counters[k] <= max_per_cohort_regime

    seq = {"c1": 0, "c2": 0, "c3": 0, "generic": 0}

    for sid in subjects:
        stays = icu[icu["subject_id"] == sid]
        if stays.empty:
            continue
        # ---- C1 / generic (test-reco) need creatinine trajectory ----
        cr = _lab_series(loader, sid, _CREATININE)
        if len(cr) >= 2:
            vals = cr["valuenum"].astype(float).tolist()
            times = cr["charttime"].tolist()
            baseline = min(vals[0], min(vals))
            # first index where KDIGO creatinine stage >= 2. Clinical floor
            # (peak >= 1.5 mg/dL AND absolute rise >= 0.3 mg/dL, KDIGO's own
            # stage-1 absolute criterion): guards against a spurious "2x" from a
            # normal-low baseline (0.3->0.6), the baseline-estimate risk flagged
            # in PHENOTYPE_INVENTORY C1.
            _SCR_FLOOR, _RISE_FLOOR = 1.5, 0.3
            t0_idx = None
            for i in range(1, len(vals)):
                peak = max(vals[: i + 1])
                rise = max(vals[j] - min(vals[:j + 1]) for j in range(1, i + 1))
                if (peak >= _SCR_FLOOR and rise >= _RISE_FLOOR
                        and kdigo_creatinine_stage(baseline, peak, rise) >= AKIStage.STAGE2):
                    t0_idx = i
                    break
            if t0_idx is not None:
                t0 = times[t0_idx]
                seq["c1"] += 1
                cid = f"c1_{seq['c1']:04d}"
                peak = max(vals[: t0_idx + 1])
                header = (
                    f"ICU patient with evolving AKI: baseline creatinine {baseline:.2f} mg/dL, "
                    f"peak {peak:.2f} mg/dL by the decision point."
                )
                vig = render_vignette(loader, sid, t0, header)
                kdp = [f"baseline_scr={baseline:.2f}", f"peak_scr={peak:.2f}", "kdigo_stage>=2"]
                # rule: KDIGO -> recheck creatinine
                if _cap("c1_aki_rrt", "rule"):
                    t1.append(build_test_reco_qa(
                        case_id=cid, cohort="c1_aki_rrt", dataset="mimic4", regime="rule",
                        correct_key="creatinine", vignette=vig, key_data_points=kdp, t0=t0,
                        rule_source="KDIGO 2012: recheck serum creatinine in evolving AKI"))
                # observed: next cohort lab after t0
                nxt = _next_lab_test_key(loader, sid, t0, "c1_aki_rrt")
                if nxt and _cap("c1_aki_rrt", "observed"):
                    t1.append(build_test_reco_qa(
                        case_id=cid, cohort="c1_aki_rrt", dataset="mimic4", regime="observed",
                        correct_key=nxt[0], vignette=vig, key_data_points=kdp + [f"next_itemid={nxt[1]}"],
                        t0=t0, source_event_ids=[nxt[1]], observed_source="stream:next_event"))
                # ---- Task 2 C1 rule item (recommend_rrt) ----
                k = _latest_value_before(_lab_series(loader, sid, next(iter(_POTASSIUM))), t0)
                ph = _latest_value_before(_lab_series(loader, sid, _PH), t0)
                bun = _latest_value_before(_lab_series(loader, sid, _BUN), t0)
                rise48 = max((vals[j] - min(vals[:j + 1]) for j in range(1, t0_idx + 1)), default=0.0)
                c1case = C1Case(cid, baseline_scr=baseline, peak_scr=peak, max_rise_48h=rise48,
                                potassium=k, ph=ph, bun=bun)
                key, src = rule_key_c1(c1case)
                if _cap("c1_aki_rrt", "rule_action"):
                    t2.append(build_action_reco_qa(
                        case_id=cid, cohort="c1_aki_rrt", dataset="mimic4", regime="rule",
                        correct_key=key, vignette=vig, key_data_points=kdp, t0=t0, rule_source=src))

            # ---- generic MIMIC test-reco (mid-timeline next-lab) ----
            if len(cr) >= 3:
                mid = times[len(times) // 2]
                nxt = _next_lab_test_key(loader, sid, mid, "generic")
                if nxt and _cap("generic", "observed"):
                    seq["generic"] += 1
                    gid = f"gen_{seq['generic']:04d}"
                    header = "Longitudinal inpatient labs; probe: which lab resolves next?"
                    t1.append(build_test_reco_qa(
                        case_id=gid, cohort="generic", dataset="mimic4", regime="observed",
                        correct_key=nxt[0], vignette=render_vignette(loader, sid, mid, header),
                        key_data_points=[f"next_itemid={nxt[1]}"], t0=mid,
                        source_event_ids=[nxt[1]], observed_source="stream:next_event"))

        # ---- C2 (vasopressor) ----
        _c2_items(loader, sid, seq, _cap, t1, t2)
        # ---- C3 (sepsis fluid) ----
        _c3_items(loader, sid, seq, _cap, t1, t2)

    return ItemBundle(task1=t1, task2=t2)


def _abx_times(loader, sid: int) -> list[datetime]:
    ie = loader.inputevents
    ie = ie[(ie["subject_id"] == sid) & ie["starttime"].notna()]
    if "ordercategoryname" in ie.columns:
        ie = ie[ie["ordercategoryname"].astype(str).str.contains("Antibiotic", case=False, na=False)]
    return sorted(ie["starttime"].tolist())


def _culture_times(loader, sid: int) -> list[datetime]:
    me = loader.microbiologyevents
    me = me[me["subject_id"] == sid]
    ts = me["charttime"].dropna().tolist()
    return sorted(ts)


def _c2_items(loader, sid, seq, cap, t1, t2) -> None:
    """C2: t0 = first vasopressor start in a suspected-infection + lactate>2 stay."""
    ie = loader.inputevents
    vp = ie[(ie["subject_id"] == sid) & ie["itemid"].isin(VASOPRESSOR_ITEMIDS) & ie["starttime"].notna()]
    if vp.empty:
        return
    cultures = _culture_times(loader, sid)
    abx = _abx_times(loader, sid)
    if not suspected_infection(cultures, abx):
        return
    lac = _lab_series(loader, sid, _LACTATE)
    starts = [VasoStart(VASOPRESSOR_ITEMIDS[int(r["itemid"])], r["starttime"],
                        float(r["rate"]) if pd.notna(r.get("rate")) else None)
              for _, r in vp.iterrows()]
    first = first_line_agent(starts)
    if first is None:
        return
    t0 = first.start
    lac_val = _latest_value_before(lac, t0)
    if lac_val is None or lac_val <= 2.0:
        return  # require septic-shock lactate signal
    seq["c2"] += 1
    cid = f"c2_{seq['c2']:04d}"
    header = (
        f"Septic-shock decision point: suspected infection (culture + antibiotics), "
        f"lactate {lac_val:.1f} mmol/L, hypotension requiring a vasopressor."
    )
    # vignette must be strictly before the pressor start (the action being predicted)
    vig = render_vignette(loader, sid, t0 - timedelta(minutes=1), header)
    kdp = [f"lactate={lac_val:.1f}", "suspected_infection=True", "map<65"]
    # rule: SSC -> norepinephrine first-line (state = not yet on pressor)
    case = C2Case(cid, suspected_infection=True, lactate=lac_val, map_below_target=True)
    key, src = rule_key_c2(case)
    if cap("c2_vasopressor", "rule"):
        t2.append(build_action_reco_qa(
            case_id=cid, cohort="c2_vasopressor", dataset="mimic4", regime="rule",
            correct_key=key, vignette=vig, key_data_points=kdp, t0=t0, rule_source=src))
    # observed: first-line agent actually chosen
    obs_map = {"norepinephrine": "start_norepinephrine", "dopamine": "start_dopamine",
               "epinephrine": "other_pressor", "phenylephrine": "other_pressor",
               "vasopressin": "add_vasopressin"}
    obs_key = obs_map.get(first.agent)
    if obs_key and cap("c2_vasopressor", "observed"):
        t2.append(build_action_reco_qa(
            case_id=cid, cohort="c2_vasopressor", dataset="mimic4", regime="observed",
            correct_key=obs_key, vignette=vig, key_data_points=kdp + [f"first_line={first.agent}"],
            t0=t0, source_event_ids=[first.agent], observed_source="stream:next_action (first-line pressor)"))
    # Task 1 C2: repeat lactate (rule) + observed next test
    if cap("c2_vasopressor", "rule_test"):
        t1.append(build_test_reco_qa(
            case_id=cid, cohort="c2_vasopressor", dataset="mimic4", regime="rule",
            correct_key="lactate", vignette=vig, key_data_points=kdp, t0=t0,
            rule_source="Sepsis-3 / SSC 2021: repeat lactate (>2 mmol/L) to guide resuscitation"))
    nxt = _next_lab_test_key(loader, sid, t0, "c2_vasopressor")
    if nxt and cap("c2_vasopressor", "observed_test"):
        t1.append(build_test_reco_qa(
            case_id=cid, cohort="c2_vasopressor", dataset="mimic4", regime="observed",
            correct_key=nxt[0], vignette=vig, key_data_points=kdp + [f"next_itemid={nxt[1]}"],
            t0=t0, source_event_ids=[nxt[1]], observed_source="stream:next_event"))


def _c3_items(loader, sid, seq, cap, t1, t2) -> None:
    """C3: t0 = first sepsis-induced hypotension (MAP<65) in a suspected-infection stay."""
    cultures = _culture_times(loader, sid)
    abx = _abx_times(loader, sid)
    if not suspected_infection(cultures, abx):
        return
    ce = loader.chartevents
    mp = ce[(ce["subject_id"] == sid) & ce["itemid"].isin(_MAP_ITEMS) & ce["charttime"].notna()]
    mp = mp[pd.to_numeric(mp["valuenum"], errors="coerce") < 65]
    if mp.empty:
        return
    mp = mp.sort_values("charttime")
    t0 = mp.iloc[0]["charttime"]
    # cumulative crystalloid up to t0 + patient weight
    ie = loader.inputevents
    flu = ie[(ie["subject_id"] == sid) & ie["itemid"].isin(CRYSTALLOID_ITEMIDS)
             & ie["starttime"].notna() & (ie["starttime"] <= t0)]
    cum_ml = float(pd.to_numeric(flu["amount"], errors="coerce").fillna(0).sum())
    wts = pd.to_numeric(ie[ie["subject_id"] == sid].get("patientweight"), errors="coerce").dropna()
    weight = float(wts.iloc[0]) if len(wts) else 80.0
    seq["c3"] += 1
    cid = f"c3_{seq['c3']:04d}"
    header = (
        f"Sepsis-induced hypotension: MAP < 65 mmHg with suspected infection; "
        f"~{cum_ml:.0f} mL crystalloid given so far (~{cum_ml / weight:.1f} mL/kg)."
    )
    vig = render_vignette(loader, sid, t0, header)
    kdp = [f"cumulative_fluid_ml={cum_ml:.0f}", f"weight_kg={weight:.0f}", "map<65"]
    case = C3Case(cid, suspected_infection=True, map_below_target=True,
                  cumulative_fluid_ml=cum_ml, weight_kg=weight, hours_since_onset=0.5)
    key, src = rule_key_c3(case)
    if cap("c3_sepsis_fluid", "rule"):
        t2.append(build_action_reco_qa(
            case_id=cid, cohort="c3_sepsis_fluid", dataset="mimic4", regime="rule",
            correct_key=key, vignette=vig, key_data_points=kdp, t0=t0, rule_source=src))
    # observed: next resuscitation action after t0 (further fluid vs vasopressor)
    nxt_flu = ie[(ie["subject_id"] == sid) & ie["itemid"].isin(CRYSTALLOID_ITEMIDS)
                 & (ie["starttime"] > t0)].sort_values("starttime")
    nxt_vp = ie[(ie["subject_id"] == sid) & ie["itemid"].isin(VASOPRESSOR_ITEMIDS)
                & (ie["starttime"] > t0)].sort_values("starttime")
    obs_key = None
    ft = nxt_flu.iloc[0]["starttime"] if not nxt_flu.empty else None
    vt = nxt_vp.iloc[0]["starttime"] if not nxt_vp.empty else None
    if ft is not None and (vt is None or ft <= vt):
        obs_key = "further_crystalloid"
    elif vt is not None:
        obs_key = "early_vasopressor"
    else:
        obs_key = "no_additional"
    if cap("c3_sepsis_fluid", "observed"):
        t2.append(build_action_reco_qa(
            case_id=cid, cohort="c3_sepsis_fluid", dataset="mimic4", regime="observed",
            correct_key=obs_key, vignette=vig, key_data_points=kdp, t0=t0,
            observed_source="stream:next_action (fluid vs pressor)"))
    # Task 1 C3: repeat lactate rule
    if cap("c3_sepsis_fluid", "rule_test"):
        t1.append(build_test_reco_qa(
            case_id=cid, cohort="c3_sepsis_fluid", dataset="mimic4", regime="rule",
            correct_key="lactate", vignette=vig, key_data_points=kdp, t0=t0,
            rule_source="Sepsis-3 / SSC 2021: repeat lactate to assess clearance"))
