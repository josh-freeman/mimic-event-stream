"""Build the self-contained QA trace-inspector HTML (open-access demo data only).

Curates a diverse demo sample + (if present) the aggregate Qwen3 scaling summary, and
injects them into inspector_template.html. Regenerate + republish any time:

  python -m tte.qa.build_inspector --out /path/inspector.html
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq

_HERE = Path(__file__).resolve().parent
_DATA = _HERE.parents[1] / "tte" / "data"
_TEMPLATE = _HERE / "inspector_template.html"
_SEED = 7


def _load(name: str) -> list[dict]:
    rows = pq.read_table(_DATA / name).to_pylist()
    return [{
        "qa_id": r["qa_id"], "task_id": r["task_id"], "dataset": r["dataset"],
        "question": r["question"], "correct_answer": r["correct_answer"],
        "options": json.loads(r["options_json"]),
        "key_data_points": json.loads(r["key_data_points_json"]),
        "metadata": json.loads(r["metadata_json"]), "vignette": r["vignette"],
    } for r in rows]


def _tags(it: dict) -> list[str]:
    t = []
    if it["correct_answer"] != "A":
        t.append("answer not at A")
    if len(it["options"]) >= 5:
        t.append("5 options")
    if "omitted" in it["vignette"]:
        t.append("long history (truncated)")
    ck = it["metadata"].get("grader", {}).get("correct_action_key", "")
    name = ck.split(":", 1)[-1].strip()
    if name and name.lower() in it["vignette"].lower():
        t.append("target already seen earlier")
    corr = it["options"][it["correct_answer"]]
    csrc = corr.split(":", 1)[0]
    if sum(1 for v in it["options"].values() if v.split(":", 1)[0] == csrc and v != corr) >= 2:
        t.append("same-modality distractors")
    if ck.startswith("procedures_icd"):
        t.append("⚠ billing-coded procedure target (day-resolution)")
    return t


def _sample(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    rng.shuffle(items)
    by = {}
    for it in items:
        by.setdefault(it["correct_answer"], []).append(it)
    picks, i, letters = [], 0, sorted(by)
    while len(picks) < n and any(by.values()):
        L = letters[i % len(letters)]
        if by[L]:
            picks.append(by[L].pop())
        i += 1
    return picks


def _scaling() -> dict:
    csvp = _DATA / "eval" / "scaling_summary.csv"
    if not csvp.exists():
        return {"status": "Sweep not complete yet — this panel fills in once "
                          "tte/data/eval/scaling_summary.csv exists.", "rows": []}
    rows = list(csv.DictReader(csvp.open()))
    if not rows:
        return {"status": "scaling_summary.csv is empty.", "rows": []}

    def size(m):
        mm = re.search(r"Qwen3-([0-9.]+)B", m)
        return float(mm.group(1)) if mm else 0.0

    sizes = sorted({size(r["model"]) for r in rows})
    cols = ["task", "dataset", "mode", "scope", "majority"] + [f"{s:g}B" for s in sizes]
    grouped: dict[tuple, dict] = {}
    for r in rows:
        key = (r["task_id"], r["dataset"], r["mode"], r["scope"])
        g = grouped.setdefault(key, {"task": r["task_id"].replace("_", " "),
            "dataset": r["dataset"], "mode": r["mode"], "scope": r["scope"],
            "majority": r.get("majority_baseline", "")})
        g[f"{size(r['model']):g}B"] = r["accuracy"]
    out = [{c: g.get(c, "") for c in cols} for g in
           sorted(grouped.values(), key=lambda x: (x["task"], x["dataset"], x["mode"], x["scope"]))]
    return {"columns": cols, "rows": out,
            "note": f"Accuracy by Qwen3 size (logprob-graded, temperature 0). "
                    f"{len(rows)} aggregate rows; majority = trivial-classifier floor."}


def _traces() -> dict:
    """Model solving traces (from tte.eval.dump_traces), or {} if not generated yet."""
    p = _DATA / "eval" / "traces.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def _rl() -> dict:
    """RL PoC reward summary (from the GRPO run), or {} if not run yet."""
    p = _DATA / "eval" / "rl_summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-action", type=int, default=6)   # trimmed — traces are the focus
    ap.add_argument("--n-test", type=int, default=4)
    ap.add_argument("--n-chains", type=int, default=2)
    args = ap.parse_args()
    rng = random.Random(_SEED)

    action = _sample(_load("action_qas_demo.parquet"), args.n_action, rng)
    test = _sample(_load("test_qas_demo.parquet"), args.n_test, rng)
    mt = _load("multiturn_qas_demo.parquet")
    chains: dict[str, list[dict]] = {}
    for it in mt:
        chains.setdefault(it["metadata"]["chain_id"], []).append(it)
    for c in chains:
        chains[c].sort(key=lambda x: x["metadata"]["turn_index"])
    cids = sorted(chains, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    sel_chains = [chains[c] for c in cids[: args.n_chains]]

    for it in action + test + [t for ch in sel_chains for t in ch]:
        it["tags"] = _tags(it)

    data = {"action": action, "test": test, "chains": sel_chains,
            "scaling": _scaling(), "traces": _traces(), "rl": _rl()}
    blob = json.dumps(data, separators=(",", ":"))
    assert "</script>" not in blob
    html = _TEMPLATE.read_text().replace("__DATA__", blob)
    Path(args.out).write_text(html)
    print(f"wrote {args.out} ({len(html)} bytes); {len(action)} action, {len(test)} test, "
          f"{len(sel_chains)} chains; scaling rows: {len(data['scaling'].get('rows', []))}")


if __name__ == "__main__":
    main()
