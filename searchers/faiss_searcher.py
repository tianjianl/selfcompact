"""FAISS dense retriever over the BrowseComp-Plus corpus (tevatron encoder)."""

import glob
import logging
import os
import pickle
import re
from itertools import chain
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset
from tevatron.retriever.arguments import ModelArguments
from tevatron.retriever.driver.encode import DenseModel
from tevatron.retriever.searcher import FaissFlatSearcher
from tqdm import tqdm
from transformers import AutoTokenizer

from .base import BaseSearcher

logger = logging.getLogger(__name__)


class FaissSearcher(BaseSearcher):
    def __init__(self, args):
        if args.model_name == "bm25":
            raise ValueError("model_name cannot be 'bm25' for FAISS searcher")
        if not args.index_path:
            raise ValueError("index_path is required for FAISS searcher")

        self.args = args
        self.retriever = None
        self.model = None
        self.tokenizer = None
        self.lookup = None
        self.docid_to_text = None

        logger.info("Initializing FAISS searcher...")

        self._load_faiss_index()

        self._load_model()

        self._load_dataset()

        logger.info("FAISS searcher initialized successfully")

    def _load_faiss_index(self) -> None:
        def pickle_load(path):
            with open(path, "rb") as f:
                reps, lookup = pickle.load(f)
            return np.array(reps), lookup

        index_files = glob.glob(self.args.index_path)
        logger.info(
            f"Pattern match found {len(index_files)} files; loading them into index."
        )

        if not index_files:
            raise ValueError(f"No files found matching pattern: {self.args.index_path}")

        # Load first shard
        p_reps_0, p_lookup_0 = pickle_load(index_files[0])
        self.retriever = FaissFlatSearcher(p_reps_0)

        # Load remaining shards
        shards = chain([(p_reps_0, p_lookup_0)], map(pickle_load, index_files[1:]))
        if len(index_files) > 1:
            shards = tqdm(
                shards, desc="Loading shards into index", total=len(index_files)
            )

        self.lookup = []
        for p_reps, p_lookup in shards:
            self.retriever.add(p_reps)
            self.lookup += p_lookup
        logger.info("FAISS index loaded on CPU (faiss-cpu).")

    def _load_model(self) -> None:
        logger.info(f"Loading model: {self.args.model_name}")

        hf_home = os.getenv("HF_HOME")
        if hf_home:
            cache_dir = hf_home
        else:
            cache_dir = None

        model_args = ModelArguments(
            model_name_or_path=self.args.model_name,
            normalize=self.args.normalize,
            pooling=self.args.pooling,
            cache_dir=cache_dir,
        )

        if self.args.torch_dtype == "float16":
            torch_dtype = torch.float16
        elif self.args.torch_dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32

        self.model = DenseModel.load(
            model_args.model_name_or_path,
            pooling=model_args.pooling,
            normalize=model_args.normalize,
            lora_name_or_path=model_args.lora_name_or_path,
            cache_dir=model_args.cache_dir,
            torch_dtype=torch_dtype,
            # attn_implementation=model_args.attn_implementation,
            attn_implementation="sdpa"
        )

        device = os.getenv("SEARCH_DEVICE", "cpu")
        self.model = self.model.to(device)
        self.model.eval()
        self._device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            (
                model_args.tokenizer_name
                if model_args.tokenizer_name
                else model_args.model_name_or_path
            ),
            cache_dir=model_args.cache_dir,
            padding_side="left",
        )

        logger.info("Model loaded successfully")

    def _load_dataset(self) -> None:
        logger.info(f"Loading dataset: {self.args.dataset_name}")

        try:
            dataset_cache = os.getenv("HF_DATASETS_CACHE")
            if dataset_cache:
                cache_dir = dataset_cache
            else:
                cache_dir = None

            ds = load_dataset(
                self.args.dataset_name, split="train", cache_dir=cache_dir
            )
            self.docid_to_text = {row["docid"]: row["text"] for row in ds}
            logger.info(f"Loaded {len(self.docid_to_text)} passages from dataset")
        except Exception as e:
            if "doesn't exist on the Hub or cannot be accessed" in str(e):
                logger.error(
                    f"Dataset '{self.args.dataset_name}' access failed. This is likely an authentication issue."
                )
                logger.error("Possible solutions:")
                logger.error("1. Ensure you are logged in to Hugging Face:")
                logger.error("   huggingface-cli login")
                logger.error("2. Set environment variable:")
                logger.error("   export HF_TOKEN=your_token_here")
                logger.error(
                    "3. Check if the dataset name is correct and you have access"
                )
                logger.error(f"Current environment variables:")
                logger.error(
                    f"   HF_TOKEN: {'Set' if os.getenv('HF_TOKEN') else 'Not set'}"
                )
                logger.error(
                    f"   HUGGINGFACE_HUB_TOKEN: {'Set' if os.getenv('HUGGINGFACE_HUB_TOKEN') else 'Not set'}"
                )

                try:
                    from huggingface_hub import HfApi

                    api = HfApi()
                    user_info = api.whoami()
                    logger.error(
                        f"   Hugging Face user: {user_info.get('name', 'Unknown')}"
                    )
                except Exception as auth_e:
                    logger.error(
                        f"   Hugging Face authentication check failed: {auth_e}"
                    )

            raise RuntimeError(
                f"Failed to load dataset '{self.args.dataset_name}': {e}"
            )

    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        if not all([self.retriever, self.model, self.tokenizer, self.lookup]):
            raise RuntimeError("Searcher not properly initialized")

        batch_dict = self.tokenizer(
            self.args.task_prefix + query,
            padding=True,
            truncation=True,
            max_length=self.args.max_length,
            return_tensors="pt",
        )

        device = getattr(self, "_device", os.getenv("SEARCH_DEVICE", "cpu"))
        batch_dict = {k: v.to(device) for k, v in batch_dict.items()}

        with torch.amp.autocast(device):
            with torch.no_grad():
                q_reps = self.model.encode_query(batch_dict)
                q_reps = q_reps.cpu().detach().numpy()

        all_scores, psg_indices = self.retriever.search(q_reps, k)

        results = []
        for score, index in zip(all_scores[0], psg_indices[0]):
            passage_id = self.lookup[index]
            passage_text = self.docid_to_text.get(passage_id, "Text not found")

            results.append(
                {"docid": passage_id, "score": float(score), "text": passage_text}
            )

        return results

    @staticmethod
    def keep_first_n_words(text: str, n: int = 1000) -> str:
        if not text:
            return ""
        count = 0
        for m in re.finditer(r'\S+', text):
            count += 1
            if count == n:
                return text[:m.end()] + '\n[Document is truncated.]'
        return text

    def get_document(self, docid: str) -> Optional[Dict[str, Any]]:
        if not self.docid_to_text:
            raise RuntimeError("Dataset not loaded")

        text = self.docid_to_text.get(docid)
        if text is None:
            return None

        max_words = int(os.getenv("GET_DOC_MAX_WORDS", "4096"))
        doc_text = text if max_words <= 0 else self.keep_first_n_words(text, max_words)
        return {
            "docid": docid,
            "text": doc_text,
        }