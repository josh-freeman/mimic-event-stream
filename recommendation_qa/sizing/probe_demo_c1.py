"""Probe the MIMIC-IV demo for cohort phenotype primitives.

Emits AGGREGATE counts and concept tables only (code + public name + count).
NO row-level patient data. Used to ground recommendation_qa/PHENOTYPE_INVENTORY.md.
"""
import os
import re
import pandas as pd

ROOT = os.environ["WMB_MIMIC4_DEMO_DIR"]

def rd(rel, **kw):
    return pd.read_csv(f"{ROOT}/{rel}.csv", low_memory=False, **kw)

def hits(df, col, pat):
    m = df[col].astype(str).str.contains(pat, case=False, regex=True, na=False)
    return df[m]

print("="*70)
print("DIMENSION TABLES")
d_lab = rd("hosp/d_labitems")            # itemid,label,fluid,category
d_items = rd("icu/d_items")              # itemid,label,abbreviation,linksto,category,unitname,param_type
print("d_labitems:", d_lab.shape, "| d_items:", d_items.shape)

def show_items(df, idcol, labelcol, extra=None, n=40, title=""):
    print(f"\n--- {title} ({len(df)}) ---")
    cols = [idcol, labelcol] + (extra or [])
    for _, r in df[cols].head(n).iterrows():
        print("   ", " | ".join(str(r[c]) for c in cols))

# ---------- C1: AKI / RRT ----------
print("\n" + "#"*70 + "\n# C1  AKI / RRT\n" + "#"*70)
# creatinine labs
show_items(hits(d_lab, "label", r"creatinin"), "itemid", "label", ["fluid","category"], title="d_labitems creatinine")
# urine output items (linksto outputevents)
ud = hits(d_items, "label", r"urine|foley|void|nephrostomy|condom cath|straight cath")
show_items(ud, "itemid", "label", ["linksto","category"], title="d_items urine/output")
# RRT / dialysis items across d_items
rrt = hits(d_items, "label", r"dialysis|crrt|cvvh|hemodial|ultrafilt|dialysate|replacement fluid|citrate|prismasate|hemofilt")
show_items(rrt, "itemid", "label", ["linksto","category","param_type"], n=60, title="d_items RRT/dialysis")
# RRT procedureevents itemids actually used
try:
    pe = rd("icu/procedureevents", usecols=["itemid"])
    pe_counts = pe["itemid"].value_counts()
    pe_rrt = rrt[rrt["linksto"]=="procedureevents"]
    print("\n--- procedureevents RRT itemid demo counts ---")
    for iid in pe_rrt["itemid"]:
        if iid in pe_counts.index:
            lbl = d_items.set_index("itemid").loc[iid,"label"]
            print(f"    {iid} | {lbl} | n_rows={pe_counts[iid]}")
except Exception as e:
    print("procedureevents probe err:", e)
# ICD procedure codes for dialysis
try:
    dproc = rd("hosp/d_icd_procedures")
    dia = hits(dproc, "long_title", r"hemodialysis|dialysis|hemofiltration")
    show_items(dia, "icd_code", "long_title", ["icd_version"], n=30, title="d_icd_procedures dialysis")
    procs = rd("hosp/procedures_icd", usecols=["subject_id","icd_code"])
    used = set(dia["icd_code"]) & set(procs["icd_code"])
    print("    dialysis ICD codes present in demo procedures_icd:", len(used))
except Exception as e:
    print("icd proc err:", e)
# baseline creatinine sources: omr + labevents
try:
    omr = rd("hosp/omr")
    print("\n--- omr result_name value_counts (top, outpatient baseline source) ---")
    print(omr["result_name"].value_counts().head(20).to_string())
except Exception as e:
    print("omr err:", e)
