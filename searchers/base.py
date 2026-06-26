"""Abstract base class for corpus retrievers."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseSearcher(ABC):
    @abstractmethod
    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """Return up to k hits as dicts: {"docid": str, "score": float, "text": str}."""

    @abstractmethod
    def get_document(self, docid: str) -> Optional[Dict[str, Any]]:
        """Return the full document {"docid": str, "text": str}, or None if not found."""
