"""TTE cohort eligibility funnels on MIMIC-IV demo.

Validates eligibility plumbing end-to-end and emits AGGREGATE step counts only
(N per step) -> cohort_sizing_demo.csv. NO row-level data.

Thresholds sourced inline (KDIGO 2012, Sepsis-3 / Singer 2016, Seymour 2016,
SOAP II / De Backer 2010, CLOVERS 2023). Demo = 100 patients: numbers validate
logic, NOT power (see PHENOTYPE_INVENTORY power section for full-MIMIC estimate).
"""
import os
import pandas as pd

ROOT = os.environ["WMB_MIMIC4_DEMO_DIR"]
def rd(rel, **kw): return pd.read_csv(f"{ROOT}/{rel}.csv", low_memory=False, **kw)

rows = []
def step(cohort, name, n): rows.append({"cohort":cohort,"step":name,"n":int(n)}); print(f"  [{cohort}] {name}: {n}")

# ---- shared base ----
icu = rd("icu/icustays", usecols=["subject_id","hadm_id","stay_id","intime","outtime","los"],
         parse_dates=["intime","outtime"])
adm = rd("hosp/admissions", usecols=["subject_id","hadm_id","admittime","dischtime","deathtime"],
         parse_dates=["admittime","dischtime","deathtime"])
print("BASE: icu stays", len(icu), "| hadm", icu['hadm_id'].nunique(), "| subjects", icu['subject_id'].nunique())
step("BASE","icu_stays",len(icu))
step("BASE","unique_patients",icu['subject_id'].nunique())

# ============================ C1: AKI-RRT ============================
print("\n=== C1 AKI-RRT ===")
# RRT initiation = first acute RRT procedureevent (KDIGO/STARRT-AKI anchor).
RRT_ITEMS = {225802:"CRRT",225803:"CVVHD",225809:"CVVHDF",225955:"SCUF",225805:"PD",225441:"Hemodialysis"}
pe = rd("icu/procedureevents", usecols=["subject_id","hadm_id","stay_id","itemid","starttime"],
        parse_dates=["starttime"])
rrt = pe[pe["itemid"].isin(RRT_ITEMS)]
step("C1","icu_stays",len(icu))
# creatinine-based AKI (KDIGO 2012: SCr >=1.5x baseline OR >=0.3 mg/dL rise in 48h, or stage as proxy)
le = rd("hosp/labevents", usecols=["subject_id","hadm_id","itemid","charttime","valuenum"],
        parse_dates=["charttime"])
scr = le[(le["itemid"]==50912) & le["valuenum"].notna()].copy()  # serum creatinine
# per-stay: any creatinine >=1.5x the stay's first (proxy baseline) -> KDIGO>=1
scr = scr.merge(icu[["stay_id","subject_id","intime","outtime"]], on="subject_id")
scr = scr[(scr["charttime"]>=scr["intime"]-pd.Timedelta(hours=6)) & (scr["charttime"]<=scr["outtime"])]
def aki_flag(g):
    base=g.sort_values("charttime")["valuenum"].iloc[0]
    return (g["valuenum"].max() >= 1.5*base) or (g["valuenum"].max()-base >= 0.3)
aki_stays = scr.groupby("stay_id").apply(aki_flag, include_groups=False)
aki_stays = set(aki_stays[aki_stays].index)
step("C1","stays_with_creatinine", scr["stay_id"].nunique())
step("C1","stays_meeting_AKI_KDIGO1+ (proxy baseline)", len(aki_stays))
step("C1","stays_with_acute_RRT_initiation", rrt["stay_id"].nunique())
# target population for RRT-timing trial: AKI stays (RRT-eligible window) -> arms = early vs delayed/never
step("C1","AKI_stays_with_RRT (would-be 'early/any')", len(aki_stays & set(rrt["stay_id"])))

# ============================ C2: vasopressor first-line ============================
print("\n=== C2 NE vs Dopamine in septic shock ===")
VP = {221906:"norepinephrine",221662:"dopamine",221289:"epinephrine",221749:"phenylephrine",222315:"vasopressin"}
ie = rd("icu/inputevents", usecols=["subject_id","hadm_id","stay_id","itemid","starttime","rate","rateuom"],
        parse_dates=["starttime"])
vp = ie[ie["itemid"].isin(VP)].copy()
step("C2","icu_stays",len(icu))
# suspected infection (Sepsis-3 / Seymour 2016): culture sampled + antibiotic within window.
micro = rd("hosp/microbiologyevents", usecols=["subject_id","hadm_id","charttime"], parse_dates=["charttime"])
abx = ie[ie["itemid"].isin([])]  # placeholder; antibiotics via ordercategory below
ie_abx = rd("icu/inputevents", usecols=["subject_id","stay_id","ordercategoryname"])
abx_stays = set(ie_abx[ie_abx["ordercategoryname"].astype(str).str.contains("Antibiotic", na=False)]["stay_id"])
susp_inf_hadm = set(micro["hadm_id"].dropna().astype(int))
icu_susp = icu[icu["hadm_id"].isin(susp_inf_hadm) | icu["stay_id"].isin(abx_stays)]
step("C2","stays_suspected_infection (culture|abx)", icu_susp["stay_id"].nunique())
# septic shock proxy: on a vasopressor (NE-equivalent) + lactate measured
lact = le[(le["itemid"].isin([50813,52442,53154])) & le["valuenum"].notna()] if False else \
       rd("hosp/labevents", usecols=["subject_id","itemid","valuenum"])
lact_subj = set(lact[(lact["itemid"].isin([50813])) & lact["valuenum"].notna() & (lact["valuenum"]>=2.0)]["subject_id"])
shock_stays = set(vp["stay_id"]) & set(icu_susp["stay_id"])
step("C2","stays_on_vasopressor", vp["stay_id"].nunique())
step("C2","stays_septic_shock (susp_inf & vasopressor)", len(shock_stays))
# first-line agent = vasopressor with earliest starttime per stay
first = vp.sort_values("starttime").groupby("stay_id").first()
first["agent"] = first["itemid"].map(VP)
fl = first.loc[list(shock_stays)] if shock_stays else first.iloc[0:0]
step("C2","septic_shock_first_line_norepinephrine", int((fl["agent"]=="norepinephrine").sum()))
step("C2","septic_shock_first_line_dopamine", int((fl["agent"]=="dopamine").sum()))
print("    first-line agent distribution (septic-shock stays):", fl["agent"].value_counts().to_dict())

# ============================ C3: sepsis fluid strategy (NULL cohort) ============================
print("\n=== C3 sepsis fluids ===")
FLUIDS = {225158:"NaCl0.9%",225828:"LR",225825:"D5NS",225823:"D5_1/2NS",226364:"OR_crystalloid",226375:"PACU_crystalloid"}
iev = rd("icu/inputevents", usecols=["subject_id","stay_id","itemid","starttime","amount","amountuom","ordercategoryname"],
         parse_dates=["starttime"])
fluid = iev[iev["itemid"].isin(FLUIDS) & (iev["amountuom"]=="ml")]
step("C3","icu_stays",len(icu))
sep_stays = shock_stays | (set(icu_susp["stay_id"]) & set(vp["stay_id"]))
step("C3","sepsis_stays (= C2 suspected_inf & vasopressor)", len(set(icu_susp['stay_id']) & set(vp['stay_id'])))
step("C3","stays_with_iv_crystalloid", fluid["stay_id"].nunique())
# early fluid volume (first 6h of stay) computable -> CLOVERS liberal(>2L) vs restrictive
fluid = fluid.merge(icu[["stay_id","intime"]], on="stay_id")
early = fluid[fluid["starttime"]<=fluid["intime"]+pd.Timedelta(hours=6)]
vol6 = early.groupby("stay_id")["amount"].sum()
step("C3","stays_with_computable_6h_fluid_volume", vol6.shape[0])
step("C3","stays_6h_volume_ge_2000ml (liberal-ish)", int((vol6>=2000).sum()))

out = pd.DataFrame(rows)
dest = os.environ.get("FUNNEL_OUT","/tmp/cohort_sizing_demo.csv")
out.to_csv(dest, index=False)
print("\nWROTE", dest, "rows", len(out))
