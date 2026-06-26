"""Corpus `get_document` tool — fetch a full BrowseComp-Plus document by docid."""

import asyncio
import os
from typing import Optional, Union

from qwen_agent.tools.base import BaseTool, register_tool
from transformers import AutoTokenizer

from tools.tool_search_bcp import SearchBCP

@register_tool("get_document", allow_overwrite=True)
class GetDocumentBCP(BaseTool):
    name = "get_document"
    description = "Retrieve a full document by its docid."
    parameters = {
        "type": "object",
        "properties": {
            "docid": {
                "type": "string",
                "description": "Document ID to retrieve",
            }
        },
        "required": ["docid"],
    }

    _doc_tokenizer = None
    DOC_MAX_TOKENS = 4096

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__(cfg)

    @classmethod
    async def get_doc_tokenizer(cls):
        if cls._doc_tokenizer is None:
            tokenizer_path = os.getenv("SNIPPET_TOKENIZER_PATH")
            if tokenizer_path:
                cls._doc_tokenizer = await asyncio.to_thread(
                    AutoTokenizer.from_pretrained, tokenizer_path
                )
        return cls._doc_tokenizer

    async def call(self, params: Union[str, dict], **kwargs) -> str:
        try:
            docid = params["docid"]
        except:
            return "[get_document] Invalid request format: Input must be a JSON object containing 'docid' field"

        try:
            searcher = await SearchBCP.get_searcher()
            result = await asyncio.to_thread(searcher.get_document, docid)
            if result is None:
                return f"[get_document] Document with docid '{docid}' not found"
        except Exception:
            return "[get_document] server error"

        # Truncate to DOC_MAX_TOKENS following the paper (Su et al., 2025).
        # Searchers return {"docid", "text"}; truncate the text body in place.
        tokenizer = await self.get_doc_tokenizer()
        if tokenizer:
            text = result["text"] if isinstance(result, dict) else result
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) > self.DOC_MAX_TOKENS:
                text = tokenizer.decode(tokens[:self.DOC_MAX_TOKENS], skip_special_tokens=True)
                if isinstance(result, dict):
                    result["text"] = text
                else:
                    result = text

        return result

    def get_tool_definitions(self):
        parameters = self.parameters.copy()
        parameters["additionalProperties"] = False
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }
