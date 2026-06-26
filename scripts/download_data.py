"""Download benchmark data for SelfCompact.

The question files (browsecomp.jsonl, browsecomp-plus-clean.jsonl,
deepsearchqa.jsonl) ship in ``data/``. This script is only needed to:

  * refresh those question files from their original sources, and/or
  * download the BrowseComp-Plus retrieval corpus + dense index (large),
    which is required for the browsecomp-plus-clean benchmark.

Usage
-----
python scripts/download_data.py                 # refresh question JSONLs
python scripts/download_data.py --corpus         # also download BCP corpus + index
"""

import argparse
import base64
import hashlib
import json
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _derive_key(password: str, length: int) -> bytes:
    key = hashlib.sha256(password.encode()).digest()
    return key * (length // len(key)) + key[: length % len(key)]


def _decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    key = _derive_key(password, len(encrypted))
    return bytes(a ^ b for a, b in zip(encrypted, key)).decode()


def download_browsecomp():
    """BrowseComp test set (OpenAI simple-evals), XOR-decrypted per the canary."""
    import pandas

    out_path = os.path.join(DATA_DIR, "browsecomp.jsonl")
    if os.path.exists(out_path):
        print(f"Already exists, skipping: {out_path}")
        return
    print("Downloading BrowseComp...")
    df = pandas.read_csv(
        "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"
    )
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        for _, row in df.iterrows():
            problem = _decrypt(row["problem"], row["canary"])
            answer = _decrypt(row["answer"], row["canary"])
            f.write(json.dumps({"problem": problem, "answer": answer}) + "\n")
    print(f"Saved {len(df)} examples to {out_path}")


def download_deepsearchqa():
    """DeepSearchQA (google/deepsearchqa) eval split."""
    out_path = os.path.join(DATA_DIR, "deepsearchqa.jsonl")
    if os.path.exists(out_path):
        print(f"Already exists, skipping: {out_path}")
        return
    print("Downloading DeepSearchQA...")
    from datasets import load_dataset

    ds = load_dataset("google/deepsearchqa", "deepsearchqa")
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        for ex in ds["eval"]:
            f.write(json.dumps({
                "problem": ex["problem"], "answer": ex["answer"],
                "problem_category": ex["problem_category"], "answer_type": ex["answer_type"],
            }) + "\n")
    print(f"Saved {len(ds['eval'])} examples to {out_path}")


def download_corpus():
    """BrowseComp-Plus corpus + qwen3-embedding-8b dense index (Tevatron)."""
    from huggingface_hub import snapshot_download

    bcp_dir = os.path.join(DATA_DIR, "browsecomp-plus")
    indexes_dir = os.path.join(bcp_dir, "indexes")
    corpus_dir = os.path.join(bcp_dir, "corpus")
    os.makedirs(bcp_dir, exist_ok=True)

    if os.path.exists(indexes_dir):
        print(f"Index already exists, skipping: {indexes_dir}")
    else:
        print("Downloading BrowseComp-Plus dense index (qwen3-embedding-8b)...")
        snapshot_download(repo_id="Tevatron/browsecomp-plus-indexes", repo_type="dataset",
                          allow_patterns="qwen3-embedding-8b/*", local_dir=indexes_dir)
    if os.path.exists(corpus_dir):
        print(f"Corpus already exists, skipping: {corpus_dir}")
    else:
        print("Downloading BrowseComp-Plus corpus...")
        snapshot_download(repo_id="Tevatron/browsecomp-plus-corpus", repo_type="dataset",
                          local_dir=corpus_dir)
    print(f"\nCorpus + index under {bcp_dir}")
    print("Point the retrieval server at it with:")
    print(f"  export INDEX_PATH='{indexes_dir}/qwen3-embedding-8b/*.pkl'")
    print("  export SEARCH_MODEL_NAME=Qwen/Qwen3-Embedding-8B")
    print("  export SEARCH_DATASET_NAME=Tevatron/browsecomp-plus-corpus")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", action="store_true",
                        help="Also download the BrowseComp-Plus corpus + dense index (large).")
    args = parser.parse_args()
    download_browsecomp()
    download_deepsearchqa()
    if args.corpus:
        download_corpus()
