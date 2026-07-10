"""vLLM-backed LetterScorer for Qwen3 (runs on GPU; imported lazily).

Grading is by option log-probability with NO output parsing (Session 4):

* non-thinking (`enable_thinking=False`): the answer letter is the immediate next
  token, so one forward pass with `logprobs` gives every letter's log-prob directly.
* thinking (`enable_thinking=True`): the model first emits a `<think>…</think>`
  block, so we generate that reasoning at temperature 0 (bounded budget) and then
  score the answer letters conditioned on the produced reasoning — still a log-prob
  argmax, never a parse of free text.

All Qwen3 sizes share this backend; the model id is a constructor arg. The pure
argmax/aggregation logic lives in `grade.py` and is unit-tested on CPU.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_NEG = -1e30  # log-prob floor for a letter absent from the top-k


class VLLMLetterScorer:
    """LetterScorer over a single Qwen3 model, one reasoning mode."""

    def __init__(
        self,
        model: str,
        enable_thinking: bool = False,
        max_think_tokens: int = 1024,
        top_logprobs: int = 20,
        **llm_kwargs,
    ) -> None:
        from vllm import LLM  # local import: GPU-only dependency

        self.model = model
        self.enable_thinking = enable_thinking
        self.max_think_tokens = max_think_tokens
        self.top_logprobs = top_logprobs
        self.llm = LLM(model=model, dtype="bfloat16", **llm_kwargs)
        self.tok = self.llm.get_tokenizer()

    def _chat_prompt(self, body: str) -> str:
        messages = [{"role": "user", "content": body}]
        return self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

    def score_letters(self, prompt: str, letters: list[str]) -> dict[str, float]:
        from vllm import SamplingParams

        base = self._chat_prompt(prompt)
        if self.enable_thinking:
            # 1) produce the reasoning deterministically, 2) score the answer letter.
            think = self.llm.generate(
                [base],
                SamplingParams(temperature=0.0, max_tokens=self.max_think_tokens),
            )
            reasoning = think[0].outputs[0].text
            base = base + reasoning
        out = self.llm.generate(
            [base],
            SamplingParams(temperature=0.0, max_tokens=1, logprobs=self.top_logprobs),
        )
        top = out[0].outputs[0].logprobs[0]  # {token_id: Logprob}
        scores: dict[str, float] = {L: _NEG for L in letters}
        for tid, lp in top.items():
            tok = self.tok.decode([tid]).strip()
            if tok in scores and lp.logprob > scores[tok]:
                scores[tok] = lp.logprob
        return scores
