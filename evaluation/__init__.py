from __future__ import annotations

from .browsecomp import BrowseCompEvaluator, BROWSECOMP_INSTRUCTION
from .deepsearchqa import DeepSearchQAEvaluator, DEEPSEARCHQA_INSTRUCTION


_BROWSECOMP_EVAL = BrowseCompEvaluator()
_DEEPSEARCHQA_EVAL = DeepSearchQAEvaluator()


def get_evaluator(task: str):
    if task == "deepsearchqa":
        return _DEEPSEARCHQA_EVAL
    return _BROWSECOMP_EVAL


def get_task_instruction(task: str) -> str:
    if task in ("browsecomp", "browsecomp-plus", "browsecomp-plus-clean"):
        return BROWSECOMP_INSTRUCTION
    if task == "deepsearchqa":
        return DEEPSEARCHQA_INSTRUCTION
    return ""


__all__ = ["get_evaluator", "get_task_instruction"]
