"""Step 6 — Deterministic Eval Benchmark Suite (`deepagent_harness.eval`)."""

from deepagent_harness.eval.e1_dataset import (
    DEFAULT_DATASET,
    EvalCase,
    EvalCategory,
    build_case_verifier,
    select_eval_cases,
)
from deepagent_harness.eval.e2_scorers import (
    CaseScorecard,
    CheckScore,
    detect_trap,
    normalize_text,
    score_case,
    score_contains,
    score_exact_match,
    score_keywords,
    score_regex,
)
from deepagent_harness.eval.e3_runner import (
    EvalCaseRun,
    EvalMode,
    EvalSuiteReport,
    print_eval_comparison,
    print_eval_report,
    run_eval_suite,
)

__all__ = [
    "DEFAULT_DATASET",
    "CaseScorecard",
    "CheckScore",
    "EvalCase",
    "EvalCaseRun",
    "EvalCategory",
    "EvalMode",
    "EvalSuiteReport",
    "build_case_verifier",
    "detect_trap",
    "normalize_text",
    "print_eval_comparison",
    "print_eval_report",
    "run_eval_suite",
    "score_case",
    "score_contains",
    "score_exact_match",
    "score_keywords",
    "score_regex",
    "select_eval_cases",
]
