# FINDINGS — TTE phenotype inventory & sizing (empirical log)

Empirical loop, same discipline as `stream_builder/FINDINGS.md`: what was tried,
what broke, what was decided. Data-governance: aggregate counts only, no rows.

Environment: MIMIC-IV demo + real EHRSHOT on the ORCD cluster, pandas **3.0.3**,
branch `claude/tte-phenotype-inventory`.

---

## 1. BLOCKER — full MIMIC-IV is staged but PERMISSION-DENIED (not missing)

The brief assumed full MIMIC-IV. Discovery (corrected):
- `…/world_model_artifacts/data_raw/` contains `mimic4_demo` (100 patients, full
  table set incl. `outputevents`, `omr`, `microbiologyevents`, `datetimeevents`),
  `mimic3_demo`, and **`mimic4_full`**.
- **`mimic4_full` is staged but locked to owner `hao_zhu` at mode `0700`**
  (`getfacl`: `user::rwx, group::---, other::---`). This account is in the owning
  group `orcd_rg_hstor005_pi_omarabu`, but group perms are `---`, so it **cannot
  list or read** the directory (`ls`/`du`/`find` → "Permission denied"). It has
  more dir entries than `mimic4_demo`, i.e. almost certainly the populated dataset.
- ⚠ **Correction:** an earlier note called `mimic4_full` an "empty placeholder."
  That was wrong — the discovery probes used `2>/dev/null`, which **silently
  swallowed the Permission-denied errors**, so `find` returned nothing and it
  looked empty. Re-run with stderr visible shows access denial, not emptiness.
- **Real EHRSHOT IS present and readable**: `…/ehrshot/EHRSHOT_ASSETS/data/ehrshot.csv`
  3.4 GB (~41 M rows) + `splits/person_id_map.csv`.

**Decision:** proceed without blocking. The **phenotype inventory** is a
schema/derivability question — fully answerable on the demo (identical schema) +
literature. **Cohort sizing** empirically needs full MIMIC; we run the funnel on
the demo to validate the logic and give a **literature-anchored power estimate**,
explicitly flagged. Empirical full-MIMIC funnels resume the moment read access is
granted — point `WMB_MIMIC4_DEMO_DIR` at `mimic4_full` (with the size-agnostic
loader) and re-run `tte/sizing/funnel.py`.

**To unblock (owner `hao_zhu` runs one of):**
- `chmod -R g+rX /orcd/…/data_raw/mimic4_full` — grant the omarabu group read
  (matches how `mimic4_demo` is already shared), or
- `setfacl -R -m u:joshinou:rX … && setfacl -R -d -m u:joshinou:rX …` — ACL for
  this account only (incl. default ACL so new files inherit it).
Then confirm the layout mirrors the demo's `hosp/` + `icu/` before pointing the loader.

---

## 2. SCALE — the demo loaders & EHRSHOT loader do not scale (as predicted)

- `loaders.DemoLoader._read` does `pd.read_csv(whole_table)` and caches it. Fine
  for 100 patients; **fatal for full MIMIC** (`labevents`/`chartevents` are 10²–10³ M
  rows). Confirmed by reading the code, not by OOM-ing a shared node.
- `ehrshot.load_ehrshot_patient` re-scans the **entire 3.4 GB** CSV per patient
  (chunked, filter by `patient_id`, **no early stop** — it keeps reading after the
  patient is found). Measured: parsing is fine (300k rows = **2.1 s**), but a full
  pass is ~5 min and the loader does a full pass *per patient*. The opt-in smoke
  test (`WMB_EHRSHOT_CSV=…`) did not finish in 15 min for this reason; a **bounded
  single-pass** read confirmed the live path works (one patient → 30 events:
  14 condition / 10 action / 6 label). `O(filesize)` per patient → unusable for
  cohort sizing as written; fix = early-stop after the patient's rows, or Parquet
  partitioned by `patient_id`.

**Decision (access path):** add a thin, size-agnostic reader behind the existing
loader API (demo path unchanged):
- MIMIC full: **DuckDB over Parquet** (or CSV) with column + `subject_id` predicate
  pushdown — no Postgres build, no whole-table load, SQL funnels run in one pass.
  A `ParquetLoader`/`DuckDBLoader` exposing the same `.labevents`, `.chartevents`,
  `.admissions_for(subject_id)` surface the extractors already call.
- EHRSHOT: convert once to Parquet **sorted/partitioned by `patient_id`**, then
  per-patient reads are a partition seek, not a 3.4 GB scan.

**Not yet shipped (deliberate):** the DuckDB/Parquet loader is *designed* above but
**not implemented**, because there is no full MIMIC-IV on disk to test it against —
shipping an unverifiable DB loader would violate the repo's "verify with real
checks" discipline. It is the first build task once the data lands. The demo
`DemoLoader` is untouched (non-destructive, per repo rule). What **is** shipped this
pass: the C1 eligibility module + 26 oracle tests, the funnel/probe scripts, and
this inventory.

---

## 3. PHENOTYPE — what the stream emits vs what the cohorts need

Grounded by probing the demo `d_items`/`d_labitems` and event counts (script
`tte/sizing/probe_demo*.py`). Highlights (full table in PHENOTYPE_INVENTORY.md):

- **Vasopressor dose is the key missing primitive.** `inputevents` carries
  `rate`, `rateuom` (**mcg/kg/min** for catecholamines, verified) and
  `patientweight` (**100 % non-null**, verified). The current `inputevents`
  extractor **drops all three**, storing only `amount`. → norepinephrine-equivalent
  dose (the C2/C3 primitive) is **derivable but not emitted**. Additive fix.
- **Urine output not wired.** `icu/outputevents` is never loaded; KDIGO's UO
  criterion (C1) needs it. Itemids verified (226559 Foley, 226560 Void, …).
- **Suspected infection not wired.** `microbiologyevents` (2,899 demo rows / 97
  subjects) + antibiotic `ordercategoryname` give the Sepsis-3 culture+abx window
  (Seymour 2016). Neither loaded today.
- **No outpatient creatinine anywhere.** `omr` (the only outpatient-measure table)
  holds **Weight / BP / BMI / Height only** — verified. So KDIGO **baseline
  creatinine** must use lowest-inpatient SCr or an eGFR-75 back-estimate; there is
  no pre-admission outpatient SCr in MIMIC. This is C1's main measurement risk
  (not recoverable from omr → flagged, spec must pick the surrogate).
- RRT initiation, all SOFA lab/vital components, crystalloid volumes, MAP/SBP:
  **present and (mostly) already emitted.**

---

## 4. DECISIONS & NEXT ACTIONS (per cohort)

**Shared / mechanical (unblocks C2 & C3, and C1's UO):**
1. Add `outputevents`, `omr`, `microbiologyevents` loaders + extractors (additive,
   behind the registry — `outputevents`→condition? *no*: urine output is an
   observation of state → condition; culture result → label/context TBD).
2. Extend the `inputevents` extractor to carry `rate`, `rateuom`, `patientweight`
   in `Event.extra` + `value_num`, enabling NE-equivalent dose. **Test-first.**
3. Add the size-agnostic `DuckDB/Parquet` loader (§2) for when full MIMIC lands.

**C1 — buildable as-specified.** Next: implement `tte/eligibility/c1_aki_rrt.py`
(KDIGO staging + acute-RRT-first time-zero + ESRD exclusion) with oracle unit
tests on hand-built creatinine/UO/RRT timelines. Lock the **baseline-creatinine
surrogate** with clinicians (lowest-inpatient vs eGFR-75).

**C2 — needs a spec change.** Next: (a) wire vasopressor rate (above); (b) **bring
the dopamine-arm power problem to the team** — recommend re-anchoring the primary
C2 contrast to a modern, well-powered first-line choice (NE ± early vasopressin, or
NE vs epinephrine) and keeping dopamine as a labeled exploratory/secular-confounder
arm. Do **not** silently ship an underpowered dopamine RCT emulation.

**C3 — buildable as-specified (null cohort).** Next: implement cumulative-fluid +
hypotension-onset + vasopressor-timing windows; it reuses C2's vasopressor timing
and the fluid itemids. Lowest risk; strongest power.

**Step 6 pre-model validation (TTE_NEXT_STEPS §3–5):** run the observational
IPW/g-formula estimate for **C1** (best-powered, cleanest anchor) against
STARRT-AKI's ~neutral / AKIKI direction once full MIMIC is staged.

---

## 5. Test/verification state
- Existing suite on real demo data: **71 passed / 1 skipped** (pandas 3.0.3).
- Real-EHRSHOT path: confirmed on live data via bounded single-pass read (the
  shipped full-scan loader is too slow to complete the opt-in smoke — see §2).
- New C1 eligibility: **26 oracle unit tests pass** (`tests/test_tte_c1.py`),
  hand-built KDIGO timelines, literal expected outputs, no MIMIC needed.
