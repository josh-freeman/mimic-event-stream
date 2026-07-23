from __future__ import annotations

from collections import Counter

from tte.rl.build_sft_cot import (
    complete_panel_records,
    rendered_token_stats,
    split_completion,
    teacher_messages,
    validate_completion,
)


def _panel() -> list[dict]:
    options = {letter: f"Action {letter}" for letter in "ABCD"}
    return [
        {
            "qa_id": f"qa-{letter}",
            "candidate_set_id": "panel-1",
            "answer": letter,
            "question": f"private timeline {letter}\n\nA. Action A\nB. Action B\nC. Action C\nD. Action D",
            "options": options,
        }
        for letter in "ABCD"
    ]


def _completion(letter: str) -> str:
    return (
        "The recent timeline contains workflow evidence that is compatible with this next "
        "recorded action. The choice also fits the ordering of the immediately preceding events.\n"
        f"Answer: {letter}"
    )


def test_teacher_sees_gold_answer_but_student_prompt_does_not():
    row = _panel()[2]
    teacher = teacher_messages(row)
    assert "known correct answer is C: Action C" in teacher[-1]["content"]
    accepted = {row["qa_id"]: _completion("C")}
    records, _ = complete_panel_records(
        [row], accepted, student_system_prompt="student", teacher_model="teacher"
    )
    assert records == []  # incomplete panels are never emitted
    assert "Synthetic-trace instruction" not in row["question"]


def test_completion_validation_is_strict():
    assert validate_completion(_completion("B"), "B") == (True, "ok")
    assert validate_completion(_completion("C"), "B")[1] == "wrong_answer"
    assert validate_completion("Some reasoning but no declaration", "B")[1] == "missing_final_answer"
    leaked = "I was given the answer, so this rationale follows it. More filler words here.\nAnswer: B"
    assert validate_completion(leaked, "B")[1] == "discloses_answer_conditioning"
    assert validate_completion("Very short.\nAnswer: B", "B")[1] == "reasoning_too_short"
    reasoning, answer = split_completion("<think>Detailed grounded rationale with enough words to pass elsewhere.</think>\nAnswer: D")
    assert reasoning == ""
    assert answer == "D"

    qwen_output = (
        "private scratch work that should not be distilled</think>\n\n"
        "The visible timeline supports this action through recent workflow and ordering evidence. "
        "This is the concise rationale that should be retained.\nAnswer: D"
    )
    assert validate_completion(qwen_output, "D") == (True, "ok")
    reasoning, answer = split_completion(qwen_output)
    assert reasoning.startswith("The visible timeline supports")
    assert "private scratch work" not in reasoning
    assert answer == "D"


def test_only_complete_panels_are_emitted_and_remain_balanced():
    rows = _panel()
    accepted = {row["qa_id"]: _completion(row["answer"]) for row in rows}
    records, dropped = complete_panel_records(
        rows,
        accepted,
        student_system_prompt="student system",
        teacher_model="Qwen/Qwen3-8B",
    )
    assert len(records) == 4
    assert dropped == {}
    labels = Counter(
        record["messages"][-1]["content"].rsplit("Answer:", 1)[-1].strip()
        for record in records
    )
    assert labels == Counter("ABCD")
    assert all(record["messages"][-1]["reasoning_content"] for record in records)
    assert all(record["chat_template_kwargs"] == {"enable_thinking": True} for record in records)
    assert all(record["messages"][1]["content"] in {row["question"] for row in rows} for record in records)

    del accepted["qa-D"]
    records, dropped = complete_panel_records(
        rows,
        accepted,
        student_system_prompt="student system",
        teacher_model="Qwen/Qwen3-8B",
    )
    assert records == []
    assert dropped == {"incomplete_teacher_panel": 1}


def test_rendered_token_stats_handles_batch_encoding_mapping():
    class FakeTokenizer:
        def apply_chat_template(self, *_args, **_kwargs):
            return {"input_ids": [[1, 2, 3, 4, 5]], "attention_mask": [[1] * 5]}

    records = [{"messages": [{"role": "assistant", "content": "Answer: A"}]}]
    stats = rendered_token_stats(FakeTokenizer(), records, seq_len=4)
    assert stats["min"] == 5
    assert stats["max"] == 5
    assert stats["over_seq_len"] == 1
