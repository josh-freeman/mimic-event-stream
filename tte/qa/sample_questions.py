"""Pretty-print a curated, deterministic sample of QA items for manual review.

Selects items with *interesting* properties (correct answer not at letter A, full
5-option sets, long truncated histories, close same-source distractors, and — for
tests — a next lab that already appeared earlier in the timeline), plus one whole
multi-turn chain. Reads open-access demo parquets by default so the output is safe to
read/share; point --parquets at the full/ehrshot splits (licensed) only locally.

  python -m tte.qa.sample_questions            # demo action+test+multiturn, ~10 items
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parents[2]
_DEMO = _REPO / "tte" / "data"


def _seeded(qa_id: str) -> int:
    return int(hashlib.sha256(qa_id.encode()).hexdigest(), 16)


def _row_to_item(r: dict) -> dict:
    r = dict(r)
    r["options"] = json.loads(r["options_json"])
    r["key_data_points"] = json.loads(r["key_data_points_json"])
    r["metadata"] = json.loads(r["metadata_json"])
    return r


def _load(path: Path) -> list[dict]:
    return [_row_to_item(r) for r in pq.read_table(path).to_pylist()]


def _interesting(it: dict) -> tuple[int, list[str]]:
    """Heuristic interest score + human tags for an item."""
    tags: list[str] = []
    score = 0
    letters = sorted(it["options"])
    correct = it["correct_answer"]
    if correct != "A":
        score += 2; tags.append(f"answer at letter {correct} (not A → placement unbiased)")
    if len(letters) >= 5:
        score += 1; tags.append(f"{len(letters)} options")
    if "omitted" in it["vignette"]:
        score += 1; tags.append("long history (older events truncated)")
    correct_key = it["metadata"].get("grader", {}).get("correct_action_key", "")
    name = correct_key.split(":", 1)[-1].strip()
    # next event's name already present earlier in the timeline (a repeat measurement/order)
    if name and name.lower() in it["vignette"].lower():
        score += 2; tags.append("next event's metric already appeared earlier (temporal repeat)")
    # distractors drawn from the same source as the answer (close, same-modality options)
    src = correct_key.split(":", 1)[0]
    same_src = sum(1 for v in it["options"].values()
                   if src and _src_of(v) == _src_of(it["options"][correct]) and v != it["options"][correct])
    if same_src >= 2:
        score += 1; tags.append("distractors share the answer's modality (fine discrimination)")
    return score, tags


def _src_of(option_text: str) -> str:
    return option_text.split(":", 1)[0].strip()


def _fmt(it: dict, tags: list[str], history_lines: int) -> str:
    vlines = it["vignette"].splitlines()
    head, body = vlines[0], vlines[1:]
    shown = body[-history_lines:] if len(body) > history_lines else body
    md = [f"### `{it['qa_id']}`",
          f"- **task**: {it['task_id']} · **dataset**: {it['dataset']}"]
    if it["metadata"].get("chain_id"):
        md.append(f"- **chain**: {it['metadata']['chain_id'][:8]} · turn {it['metadata']['turn_index']}"
                  f" · prior_actions={it['metadata'].get('prior_action_keys')}")
    if tags:
        md.append("- **why interesting**: " + "; ".join(tags))
    md.append("")
    md.append("_Vignette (tail):_")
    md.append("```")
    md.append(head)
    if len(body) > history_lines:
        md.append(f"… (showing last {history_lines} of {len(body)} event lines)")
    md.extend(shown)
    md.append("```")
    md.append(f"**Q:** {it['question']}")
    for L in sorted(it["options"]):
        mark = " ✅" if L == it["correct_answer"] else ""
        md.append(f"- **{L}.** {it['options'][L]}{mark}")
    md.append(f"- key_data_points: `{it['key_data_points']}`")
    md.append("")
    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquets", nargs="+", default=[
        str(_DEMO / "action_qas_demo.parquet"),
        str(_DEMO / "test_qas_demo.parquet"),
    ])
    ap.add_argument("--multiturn", default=str(_DEMO / "multiturn_qas_demo.parquet"))
    ap.add_argument("--n-per-task", type=int, default=4)
    ap.add_argument("--history-lines", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    blocks: list[str] = ["# QA sample for manual review (open-access demo)\n"]
    for p in args.parquets:
        items = _load(Path(p))
        scored = sorted(items, key=lambda it: (-_interesting(it)[0], _seeded(it["qa_id"])))
        picks = scored[: args.n_per_task]
        blocks.append(f"## {picks[0]['task_id']} — {len(items)} items, showing {len(picks)}\n")
        for it in picks:
            _s, tags = _interesting(it)
            blocks.append(_fmt(it, tags, args.history_lines))

    # one whole multi-turn chain, earliest by chain hash
    mt = _load(Path(args.multiturn))
    chains: dict[str, list[dict]] = {}
    for it in mt:
        chains.setdefault(it["metadata"]["chain_id"], []).append(it)
    cid = min(chains, key=lambda c: _seeded(c))
    turns = sorted(chains[cid], key=lambda x: x["metadata"]["turn_index"])
    blocks.append(f"## multi-turn chain `{cid[:8]}` — {len(turns)} turns (coherence over time)\n")
    for it in turns:
        _s, tags = _interesting(it)
        blocks.append(_fmt(it, tags, args.history_lines))

    text = "\n".join(blocks)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
