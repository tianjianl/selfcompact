from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict


class Evaluator(ABC):
    """Base class for LLM-as-judge evaluators."""

    @abstractmethod
    def build_prompt(self, prediction: str, item: Dict) -> str:
        raise NotImplementedError

    @abstractmethod
    def parse_response(self, judge_text: str) -> Dict:
        raise NotImplementedError

    @abstractmethod
    def default_response(self, err_msg: str = "") -> Dict:
        raise NotImplementedError

    @abstractmethod
    async def compute_score(self, prediction: str, item: Dict, error: bool = False, err_msg: str = "") -> Dict:
        """Compute the evaluation score for a prediction."""
        raise NotImplementedError
