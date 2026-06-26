"""Corpus `search` tool — dense/BM25 retrieval over the BrowseComp-Plus corpus."""

import asyncio
import os
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

from transformers import AutoTokenizer
from qwen_agent.tools.base import BaseTool, register_tool

from searchers import get_searcher_class

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_frontmatter(text: str) -> Tuple[str, str]:
    """Extract YAML-style ``title`` from a ``--- ... ---`` header; return (title, body)."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return "", text
    title = ""
    for line in m.group(1).split("\n"):
        if line.lower().startswith("title:"):
            title = line.split(":", 1)[1].strip()
            break
    return title, text[m.end():]

@register_tool("search", allow_overwrite=True)
class SearchBCP(BaseTool):
    name = "search"
    description = "Perform a search on a knowledge source. Returns top-5 hits with docid, score, and snippet. The snippet contains the document's contents (may be truncated based on token limits)."
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query string",
            }
        },
        "required": ["query"],
    }
    
    _searcher = None
    _searcher_lock = None
    _snippet_tokenizer = None

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__(cfg)
    
    @classmethod
    def _get_env_int(cls, key: str, default: int) -> int:
        value = os.getenv(key)
        if value is None:
            return default
        try:
            return int(value)
        except ValueError:
            return default

    @classmethod
    def _get_env_bool(cls, key: str, default: bool = False) -> bool:
        value = os.getenv(key)
        if value is None:
            return default
        return value.lower() in {"1", "true", "yes", "y", "on"}

    @classmethod
    def _build_searcher_from_env(cls):
        searcher_type = os.getenv("SEARCHER_TYPE", "faiss")
        searcher_cls = get_searcher_class(searcher_type)

        args = SimpleNamespace(
            index_path=os.getenv("INDEX_PATH"),
            model_name=os.getenv("SEARCH_MODEL_NAME"),
            normalize=cls._get_env_bool("SEARCH_NORMALIZE", True),
            pooling=os.getenv("SEARCH_POOLING", "eos"),
            torch_dtype=os.getenv("SEARCH_TORCH_DTYPE", "float16"),
            dataset_name=os.getenv("SEARCH_DATASET_NAME"),
            task_prefix=os.getenv(
                "SEARCH_TASK_PREFIX",
                "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
            ),
            max_length=cls._get_env_int("SEARCH_MAX_LENGTH", 8192),
        )

        if not args.index_path:
            raise ValueError("INDEX_PATH is required for local searcher (e.g. /path/to/corpus.shard*.pkl)")

        return searcher_cls(args)

    @classmethod
    async def get_searcher(cls):
        if cls._searcher is not None:
            return cls._searcher

        # Lazy initialization of lock (must be done in async context)
        if cls._searcher_lock is None:
            cls._searcher_lock = asyncio.Lock()

        async with cls._searcher_lock:
            if cls._searcher is None:
                cls._searcher = await asyncio.to_thread(cls._build_searcher_from_env)
        return cls._searcher

    @classmethod
    async def get_snippet_tokenizer(cls):
        snippet_max_tokens = cls._get_env_int("SNIPPET_MAX_TOKENS", 512)
        if snippet_max_tokens <= 0:
            return None
        if cls._snippet_tokenizer is None:
            tokenizer_path = os.getenv("SNIPPET_TOKENIZER_PATH")
            cls._snippet_tokenizer = await asyncio.to_thread(
                AutoTokenizer.from_pretrained, tokenizer_path
            )
        return cls._snippet_tokenizer
    
    async def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            query = params["query"]
        except:
            return "[search] Invalid request format: Input must be a JSON object containing 'query' field"

        try:
            searcher = await self.get_searcher()
            k = self._get_env_int("SEARCH_K", 5)
            candidates = await asyncio.to_thread(searcher.search, query, k)

            if self._get_env_bool("AUTO_FETCH", False):
                return await self._format_auto_fetch(candidates)

            snippet_max_tokens = self._get_env_int("SNIPPET_MAX_TOKENS", 512)
            if snippet_max_tokens > 0:
                tokenizer = await self.get_snippet_tokenizer()
            else:
                tokenizer = None

            if snippet_max_tokens > 0 and tokenizer:
                for cand in candidates:
                    text = cand["text"]
                    tokens = tokenizer.encode(text, add_special_tokens=False)
                    if len(tokens) > snippet_max_tokens:
                        truncated_tokens = tokens[:snippet_max_tokens]
                        cand["snippet"] = tokenizer.decode(
                            truncated_tokens, skip_special_tokens=True
                        )
                    else:
                        cand["snippet"] = text
            else:
                for cand in candidates:
                    cand["snippet"] = cand["text"]

            results: List[Dict[str, Any]] = []
            for cand in candidates:
                if cand.get("score") is None:
                    results.append({"docid": cand["docid"], "snippet": cand["snippet"]})
                else:
                    results.append(
                        {
                            "docid": cand["docid"],
                            "score": cand["score"],
                            "snippet": cand["snippet"],
                        }
                    )
        except Exception as e:
            return "[search] server error"
        return results

    async def _format_auto_fetch(self, candidates: List[Dict[str, Any]]) -> str:
        max_tokens = self._get_env_int("AUTO_FETCH_MAX_TOKENS", 2048)
        tokenizer = await self.get_snippet_tokenizer() if max_tokens > 0 else None
        parts: List[str] = []
        for i, cand in enumerate(candidates, start=1):
            title, body = _parse_frontmatter(cand["text"])
            if not title:
                title = f"docid {cand['docid']}"
            if max_tokens > 0 and tokenizer:
                tokens = tokenizer.encode(body, add_special_tokens=False)
                if len(tokens) > max_tokens:
                    body = tokenizer.decode(tokens[:max_tokens], skip_special_tokens=True)
            parts.append(f"Doc {i} - {title} - {body}")
        return "\n\n".join(parts)

    def get_tool_definitions(self):
        parameters = self.parameters.copy()
        parameters["additionalProperties"] = False
        if self._get_env_bool("AUTO_FETCH", False):
            k = self._get_env_int("SEARCH_K", 5)
            max_tokens = self._get_env_int("AUTO_FETCH_MAX_TOKENS", 2048)
            description = (
                f"Perform a search on a knowledge source. Returns the top-{k} hits as "
                f"plain text in the form 'Doc i - <title> - <body>', one per hit, "
                f"separated by blank lines. Each body is the document content "
                f"truncated to ~{max_tokens} tokens."
            )
        else:
            description = self.description
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": description,
                "parameters": parameters,
            },
        }
