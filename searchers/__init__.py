"""Corpus retrievers for the BrowseComp-Plus task.

Selected at runtime by the SEARCHER_TYPE env var ("faiss" default, or "bm25").
Each backend is imported lazily so missing heavy deps (tevatron/faiss, pyserini)
only error when that backend is actually requested.
"""

from .base import BaseSearcher

_SEARCHERS = {"faiss": ("faiss_searcher", "FaissSearcher"),
              "bm25": ("bm25_searcher", "BM25Searcher")}


def get_searcher_class(name: str):
    if name not in _SEARCHERS:
        raise ValueError(f"Unknown SEARCHER_TYPE={name!r}; expected one of {list(_SEARCHERS)}")
    module_name, class_name = _SEARCHERS[name]
    module = __import__(f"searchers.{module_name}", fromlist=[class_name])
    return getattr(module, class_name)


__all__ = ["BaseSearcher", "get_searcher_class"]
