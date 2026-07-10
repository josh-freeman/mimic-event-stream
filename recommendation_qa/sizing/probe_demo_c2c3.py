"""Probe demo for C2 (sepsis/vasopressors) and C3 (fluids/hypotension).
Aggregate counts + concept tables only."""
import os
import pandas as pd

ROOT = os.environ["WMB_MIMIC4_DEMO_DIR"]
def rd(rel, **kw): return pd.read_csv(f"{ROOT}/{rel}.csv", low_memory=False, **kw)
def hits(df, col, pat):
    m = df[col].astype(str).str.contains(pat, case=False, regex=True, na=False)
    return df[m]

d_items = rd("icu/d_items")

print("#"*70 + "\n# C2  VASOPRESSORS (inputevents itemids)\n" + "#"*70)
vp = hits(d_items, "label", r"norepinephrine|epinephrine|dopamine|dobutamine|phenylephrine|vasopressin|milrinone|angiotensin|levophed|neosynephrine")
vp = vp[vp["linksto"]=="inputevents"]
ie = rd("icu/inputevents", usecols=["itemid","amount","amountuom","rate","rateuom","patientweight","ordercategoryname"])
iec = ie["itemid"].value_counts()
lab = d_items.set_index("itemid")["label"]
for _, r in vp.iterrows():
    iid=r["itemid"]; n=int(iec.get(iid,0))
    print(f"    {iid} | {r['label']} | {r.get('unitname')} | demo_rows={n}")
print("\n  inputevents has rate/rateuom/patientweight cols:", [c for c in ['rate','rateuom','patientweight'] if c in ie.columns])
print("  sample rateuom values for vasopressor rows:")
vset=set(vp["itemid"])
sub=ie[ie["itemid"].isin(vset)]
print("   ", sub["rateuom"].value_counts().to_dict())
print("    patientweight non-null frac in inputevents: %.2f" % ie["patientweight"].notna().mean())

print("\n# weight items (chartevents) for dosing")
w = hits(d_items, "label", r"^admission weight|daily weight|weight \(")
for _, r in w.head(20).iterrows():
    print(f"    {r['itemid']} | {r['label']} | {r['linksto']}")

print("\n# vasopressors in prescriptions (drug names)")
rx = rd("hosp/prescriptions", usecols=["drug"])
rxh = hits(rx, "drug", r"norepinephrine|dopamine|epinephrine|phenylephrine|vasopressin|dobutamine|levophed")
print("   ", rxh["drug"].str.lower().value_counts().head(20).to_dict())

print("\n# SOFA / septic-shock component availability (labs + items)")
d_lab = rd("hosp/d_labitems")
for name,pat,tbl in [("bilirubin",r"bilirubin, total",d_lab),("platelet",r"platelet count",d_lab),
                     ("lactate",r"^lactate$",d_lab),("creatinine",r"^creatinine$",d_lab)]:
    h=hits(tbl,"label",pat); ids=h[h["fluid"]=="Blood"]["itemid"].tolist() if "fluid" in h else []
    print(f"    lab {name}: itemids(Blood)={ids[:5]}")
gcs = hits(d_items,"label",r"GCS|Glasgow")
print("    GCS items:", gcs["itemid"].tolist()[:8])
bp = hits(d_items,"label",r"Arterial Blood Pressure mean|Non Invasive Blood Pressure mean|^ABP mean|Mean Arterial")
print("    MAP items:", [(int(r['itemid']),r['label']) for _,r in bp.head(8).iterrows()])
fio2 = hits(d_items,"label",r"Inspired O2 Fraction|FiO2|PO2.*arterial|Arterial O2 pressure")
print("    FiO2/PaO2 items:", [(int(r['itemid']),r['label']) for _,r in fio2.head(8).iterrows()])

print("\n# suspected infection: microbiologyevents present?")
import os.path as op
print("    microbiologyevents.csv exists:", op.exists(f"{ROOT}/hosp/microbiologyevents.csv"))
mb = rd("hosp/microbiologyevents", usecols=["subject_id","charttime"])
print("    micro rows demo:", len(mb), "| subjects:", mb["subject_id"].nunique())

print("\n" + "#"*70 + "\n# C3  IV FLUIDS / HYPOTENSION\n" + "#"*70)
fl = hits(d_items, "label", r"NaCl 0.9%|sodium chloride 0.9|lactated ringer|^LR$|plasmalyte|^D5|albumin 5%|albumin 25%|^OR Crystalloid|crystalloid|^Dextrose 5")
fl = fl[fl["linksto"]=="inputevents"]
for _, r in fl.head(30).iterrows():
    n=int(iec.get(r["itemid"],0))
    print(f"    {r['itemid']} | {r['label']} | {r['category']} | demo_rows={n}")
print("\n  inputevents amountuom distribution (volume units):")
print("   ", ie["amountuom"].value_counts().head(10).to_dict())
print("\n  ordercategoryname (for bolus vs maintenance):")
print("   ", ie["ordercategoryname"].value_counts().head(15).to_dict())
