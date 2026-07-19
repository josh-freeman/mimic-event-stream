"""Build patient-disjoint, option-balanced splits for direct SFT.

The source action parquet is used only as a carrier for decision points, timelines,
and observed next actions. Its legacy distractors are discarded. After patients are
assigned to train/validation/eval, rows are grouped into four-item matched panels:

* four different patients with four distinct observed next actions;
* the same A-D option text and ordering for all four rows;
* each letter and action is correct exactly once within the panel;
* no impossible ``No action`` option.

This makes every option identity correct on exactly 25% of its appearances. Patient
partitioning happens before panel construction, so panels never cross data splits.

Example::

  python -m tte.rl.make_split \
      --parquet tte/data/action_qas_full.parquet \
      --out-dir /orcd/pool/007/joshinou/tte_rl_data/panel_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from tte.eval.grade import render_mcq_prompt

_REPO = Path(__file__).resolve().parents[2]
_LETTERS = "ABCD"
_SPLIT_SALT = "tte-rl-panel-split-v1"


def _hash_fraction(text: str) -> float:
    h = hashlib.sha1(text.encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _partition(
    subject_id: int,
    *,
    eval_frac: float,
    val_frac: float,
    salt: str = _SPLIT_SALT,
) -> str:
    """Deterministically assign a whole patient to train, validation, or eval."""
    if subject_id < 0:
        raise ValueError(f"invalid subject_id: {subject_id}")
    if not 0 <= eval_frac < 1 or not 0 <= val_frac < 1:
        raise ValueError("eval_frac and val_frac must be in [0, 1)")
    if eval_frac + val_frac >= 1:
        raise ValueError("eval_frac + val_frac must be < 1")
    x = _hash_fraction(f"{salt}:{subject_id}")
    if x < eval_frac:
        return "eval"
    if x < eval_frac + val_frac:
        return "val"
    return "train"


def _is_eval(subject_id: int, eval_frac: float, salt: str = _SPLIT_SALT) -> bool:
    """Backward-compatible patient-level eval predicate."""
    return _partition(subject_id, eval_frac=eval_frac, val_frac=0.0, salt=salt) == "eval"


@dataclass(frozen=True)
class Candidate:
    qa_id: str
    subject_id: int
    vignette: str
    task_question: str
    correct_key: str
    correct_display: str

    @property
    def source(self) -> str:
        return self.correct_key.split(":", 1)[0]


def _candidate(item: dict) -> Candidate:
    """Extract the positive action and discard all legacy distractors."""
    metadata = json.loads(item["metadata_json"])
    subject_id = int(metadata.get("subject_id", -1))
    correct_key = str(metadata.get("grader", {}).get("correct_action_key", "")).strip()
    options = json.loads(item["options_json"])
    correct_letter = item["correct_answer"]
    if subject_id < 0:
        raise ValueError(f"{item['qa_id']}: missing subject_id")
    if not correct_key:
        raise ValueError(f"{item['qa_id']}: missing correct action key")
    if correct_letter not in options:
        raise ValueError(f"{item['qa_id']}: correct letter absent from options")
    correct_display = str(options[correct_letter]).strip()
    if not correct_display:
        raise ValueError(f"{item['qa_id']}: empty correct option text")
    return Candidate(
        qa_id=item["qa_id"],
        subject_id=subject_id,
        vignette=item["vignette"],
        task_question=item["question"],
        correct_key=correct_key,
        correct_display=correct_display,
    )


def _take_eligible(
    queue: deque[Candidate],
    *,
    used_subjects: set[int],
    used_displays: set[str],
) -> Candidate | None:
    """Pop the first eligible row while preserving deterministic queue order."""
    for _ in range(len(queue)):
        candidate = queue.popleft()
        if (
            candidate.subject_id not in used_subjects
            and candidate.correct_display not in used_displays
        ):
            return candidate
        queue.append(candidate)
    return None


def _rows_for_panel(members: list[Candidate], *, panel_id: str) -> list[dict]:
    ordered = sorted(
        members,
        key=lambda c: _sha16(f"{panel_id}|{c.correct_key}|{c.correct_display}"),
    )
    option_keys = [c.correct_key for c in ordered]
    options = {letter: c.correct_display for letter, c in zip(_LETTERS, ordered)}
    letter_for_key = {c.correct_key: letter for letter, c in zip(_LETTERS, ordered)}
    rows: list[dict] = []
    for member in members:
        answer = letter_for_key[member.correct_key]
        qa_id = f"{member.qa_id}_panel_{panel_id}"
        rows.append({
            "question": render_mcq_prompt({
                "vignette": member.vignette,
                "question": member.task_question,
                "options": options,
            }),
            "answer": answer,
            "subject_id": member.subject_id,
            "qa_id": qa_id,
            "original_qa_id": member.qa_id,
            "correct_key": member.correct_key,
            "candidate_set_id": panel_id,
            "option_keys": option_keys,
            "options": options,
            "task_question": member.task_question,
        })
    return sorted(rows, key=lambda r: r["answer"])


def _panels_for_source(
    candidates: list[Candidate],
    *,
    salt: str,
    max_panels: int,
) -> list[list[dict]]:
    """Greedily build deterministic panels within one action source table."""
    by_key: dict[str, deque[Candidate]] = {}
    for key, members in sorted(
        _group_by_key(candidates).items(), key=lambda kv: kv[0]
    ):
        ordered = sorted(members, key=lambda c: _sha16(f"{salt}|row|{c.qa_id}"))
        by_key[key] = deque(ordered)

    panels: list[list[dict]] = []
    round_index = 0
    while len(panels) < max_panels:
        active_keys = [key for key, queue in by_key.items() if queue]
        if len(active_keys) < len(_LETTERS):
            break
        active_keys.sort(
            key=lambda key: (
                -len(by_key[key]),
                _sha16(f"{salt}|round|{round_index}|{key}"),
            )
        )
        selected: list[Candidate] = []
        used_subjects: set[int] = set()
        used_displays: set[str] = set()
        selected_keys: list[str] = []
        for key in active_keys:
            candidate = _take_eligible(
                by_key[key],
                used_subjects=used_subjects,
                used_displays=used_displays,
            )
            if candidate is None:
                continue
            selected.append(candidate)
            selected_keys.append(key)
            used_subjects.add(candidate.subject_id)
            used_displays.add(candidate.correct_display)
            if len(selected) == len(_LETTERS):
                break
        if len(selected) < len(_LETTERS):
            for key, candidate in zip(reversed(selected_keys), reversed(selected)):
                by_key[key].appendleft(candidate)
            break
        panel_id = _sha16(salt + "|" + "|".join(sorted(c.qa_id for c in selected)))
        panels.append(_rows_for_panel(selected, panel_id=panel_id))
        round_index += 1
    return panels


def _group_by_key(candidates: list[Candidate]) -> dict[str, list[Candidate]]:
    grouped: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[candidate.correct_key].append(candidate)
    return grouped


def _panelize(candidates: list[Candidate], *, salt: str, max_items: int) -> list[dict]:
    """Return complete matched panels, deterministically capped as whole panels."""
    if max_items <= 0 or max_items % len(_LETTERS):
        raise ValueError("max_items must be a positive multiple of 4")
    max_panels = max_items // len(_LETTERS)
    by_source: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_source[candidate.source].append(candidate)

    panels: list[list[dict]] = []
    for source, source_candidates in sorted(by_source.items()):
        panels.extend(_panels_for_source(
            source_candidates,
            salt=f"{salt}|{source}",
            max_panels=max_panels,
        ))
    panels.sort(key=lambda panel: panel[0]["candidate_set_id"])
    panels = panels[:max_panels]
    rows = [row for panel in panels for row in panel]
    if len(rows) != max_items:
        raise AssertionError(
            f"{salt}: requested {max_items} rows but only formed {len(rows)} "
            "under the distinct patient/action/display constraints"
        )
    _validate_panels(rows, split=salt)
    return rows


def _validate_panels(rows: list[dict], *, split: str) -> None:
    """Fail closed if any option-only or patient-within-panel invariant is broken."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["candidate_set_id"]].append(row)
    appearances: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for panel_id, members in grouped.items():
        if len(members) != len(_LETTERS):
            raise AssertionError(f"{split}/{panel_id}: incomplete panel")
        if {m["answer"] for m in members} != set(_LETTERS):
            raise AssertionError(f"{split}/{panel_id}: answers are not A-D exactly once")
        if len({m["subject_id"] for m in members}) != len(_LETTERS):
            raise AssertionError(f"{split}/{panel_id}: repeated patient")
        if len({m["correct_key"] for m in members}) != len(_LETTERS):
            raise AssertionError(f"{split}/{panel_id}: repeated correct action")
        if len({json.dumps(m["options"], sort_keys=True) for m in members}) != 1:
            raise AssertionError(f"{split}/{panel_id}: option sets or ordering differ")
        option_keys = members[0]["option_keys"]
        if len(option_keys) != len(_LETTERS) or any("E" in m["options"] for m in members):
            raise AssertionError(f"{split}/{panel_id}: expected A-D options only")
        for key in option_keys:
            appearances[key] += len(_LETTERS)
        for member in members:
            correct[member["correct_key"]] += 1
    for key, n_correct in correct.items():
        if appearances[key] != len(_LETTERS) * n_correct:
            raise AssertionError(f"{split}: option propensity is not 25% for {key}")


def _options_only(row: dict) -> dict:
    ablated = dict(row)
    ablated["question"] = render_mcq_prompt({
        "vignette": "",
        "question": row["task_question"],
        "options": row["options"],
    })
    return ablated


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet", default=str(_REPO / "tte" / "data" / "action_qas_full.parquet"))
    ap.add_argument("--out-dir", default="/orcd/pool/007/joshinou/tte_rl_data/panel_v1")
    ap.add_argument("--eval-frac", type=float, default=0.15)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--max-train", type=int, default=12000)
    ap.add_argument("--max-val", type=int, default=500)
    ap.add_argument("--max-eval", type=int, default=3000)
    args = ap.parse_args()

    table = pq.read_table(args.parquet, columns=[
        "qa_id", "vignette", "question", "options_json", "correct_answer", "metadata_json",
    ])
    partitions: dict[str, list[Candidate]] = {"train": [], "val": [], "eval": []}
    for item in table.to_pylist():
        candidate = _candidate(item)
        name = _partition(
            candidate.subject_id,
            eval_frac=args.eval_frac,
            val_frac=args.val_frac,
        )
        partitions[name].append(candidate)

    limits = {"train": args.max_train, "val": args.max_val, "eval": args.max_eval}
    outputs: dict[str, list[dict]] = {}
    for name in ("train", "val", "eval"):
        outputs[name] = _panelize(
            partitions[name],
            salt=f"panel-v1|{name}",
            max_items=limits[name],
        )

    patient_sets = {name: {row["subject_id"] for row in rows} for name, rows in outputs.items()}
    for left, right in (("train", "val"), ("train", "eval"), ("val", "eval")):
        overlap = patient_sets[left] & patient_sets[right]
        if overlap:
            raise AssertionError(f"patient overlap {left}/{right}: {len(overlap)}")

    out = Path(args.out_dir)
    for name, rows in outputs.items():
        _write_jsonl(out / f"action_{name}.jsonl", rows)
        panels = len(rows) // len(_LETTERS)
        print(f"{name}: {len(rows)} items / {panels} panels / {len(patient_sets[name])} patients")
    _write_jsonl(out / "action_eval_ablated.jsonl", [_options_only(r) for r in outputs["eval"]])
    print("panel invariants: PASS (same A-D options; every option correct once; no E)")
    print("patient overlap train/val/eval: 0")
    print(f"wrote balanced splits -> {out}")


if __name__ == "__main__":
    main()
