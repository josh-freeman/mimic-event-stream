"""Deterministic QA generation for recommendation-testing.

Unlike `wmbio.qa.generate` (a stochastic big-LLM call, temperature 0.7), this
builds QA items whose *graded* content — question, options, correct answer — is
computed deterministically from the rule-based cohort logic in `recommendation_qa.eligibility`.
Same input -> byte-identical item (stable `qa_id`, no timestamps inside the
record). An optional small-model paraphraser may reword only the prose vignette;
it can never touch a graded field.
"""
from .recommendation_qa import (
    C1Case,
    RecKey,
    IdentityParaphraser,
    TemplateParaphraser,
    conventional_rrt_indication,
    recommend_rrt,
    build_c1_recommendation_qa,
)

__all__ = [
    "C1Case",
    "RecKey",
    "IdentityParaphraser",
    "TemplateParaphraser",
    "conventional_rrt_indication",
    "recommend_rrt",
    "build_c1_recommendation_qa",
]
