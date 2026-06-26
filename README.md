# SelfCompact

A deep-research agent that **decides for itself when to compress its own context**.

Long-horizon search agents pile up a huge history — search results, fetched
documents, reasoning — that must eventually be compressed into a summary. The
question is *when*: compressing mid-thought or while stuck discards information
the agent still needs; compressing at a clean stopping point is nearly free.
SelfCompact lets the model judge that from its own trajectory with a
first-principles rubric, and compresses only when it is safe.

> This repo is about the **compaction policy**, not headline accuracy. The three
> policies share one ReAct loop and one compression step, and differ *only* in
> when the history is compressed.

## Policies (`--policy`)

| value         | compresses when…                                              |
|---------------|---------------------------------------------------------------|
| `none`        | never (baseline)                                              |
| `fixed`       | every `N` tool calls (`--summarize_every_n_calls`)            |
| `selfcompact` | the model's own rubric says it is safe (gated; see below)     |

Compression is always **self-summarization**: the research model writes the
summary, and the history resets to `[system, question, summary, "continue"]`.

### First-principles rubric (`selfcompact`)

After a tool round — once cheap gates pass (min round, min tokens, period,
per-trajectory cap) — the model answers four questions about its own trajectory.
Compression fires only when **all four** hold:

- **C1 Closed-unit** — the last step is finished, not mid-thought.
- **C2 Summarizable** — the state reduces to 3–5 citable facts without loss.
- **C3 Progress** — something new happened since the last compression.
- **N1 Not-stuck** — the agent is *not* stuck (stuck ⇒ diagnose, not summarize, so it **blocks** compression).

The rubric and summarize probes append a single user turn to the unchanged
trajectory (so the KV prefix cache is reused) and run with no tools, so they
never spend a tool call. Prompt: `SELFCHECK_PROMPT` in `prompts.py`; rule:
`first_principles_verdict` in `agent.py`.

## Benchmarks (`--dataset`)

| value                   | source                       | tools                                     |
|-------------------------|------------------------------|-------------------------------------------|
| `browsecomp`            | BrowseComp (OpenAI)          | live web (`search`, `visit`)              |
| `deepsearchqa`          | DeepSearchQA (Google)        | live web (`search`, `visit`)              |
| `browsecomp-plus-clean` | BrowseComp-Plus (Tevatron)   | local corpus (`search`, `get_document`)   |

Question files ship in `data/`; the BrowseComp-Plus corpus is downloaded
separately (below).

## Install

```bash
pip install -r requirements.txt
cp .env.example .env      # fill in keys (Serper, OpenAI judge)
```

Python ≥ 3.10. FAISS retrieval (`tevatron`) and BM25 (`pyserini`) are optional —
install them only for `browsecomp-plus-clean` (see `requirements.txt`).

## Run

**1. Serve the model** (any OpenAI-compatible endpoint; vLLM example):

```bash
vllm serve zai-org/GLM-4.7-Flash --served-model-name GLM-4.7-Flash --port 8000
```

`run.py` reaches it via `--api_base` (default `http://localhost:8000/v1`) and
infers per-model thinking modes from `--model`. If `--model` is a served name,
not a HF path, also pass `--tokenizer_model <hf-repo>` so the token budget and
compaction thresholds are exact (otherwise a rough `chars/4` estimate is used).

**2a. Web tools** (`browsecomp`, `deepsearchqa`) — start the search/visit server
(needs a [Serper](https://serper.dev) key; binds to localhost and has no auth, so
don't expose it):

```bash
export SERPER_KEY_ID=...
python tools/serve_search.py            # serves :8765, the client default
```

**2b. Corpus** (`browsecomp-plus-clean`) — download the index, point the
in-process retriever at it (the `.pkl` index is unpickled, so only use trusted
indexes):

```bash
python scripts/download_data.py --corpus
export SEARCHER_TYPE=faiss
export INDEX_PATH='data/browsecomp-plus/indexes/qwen3-embedding-8b/*.pkl'
export SEARCH_MODEL_NAME=Qwen/Qwen3-Embedding-8B
export SEARCH_DATASET_NAME=Tevatron/browsecomp-plus-corpus
export SNIPPET_TOKENIZER_PATH=Qwen/Qwen3-Embedding-8B
export SEARCH_DEVICE=cuda                # embedding model runs in the agent process
```

**3. Run** (judge needs `OPENAI_API_KEY`; default judge `gpt-4.1`):

```bash
python run.py --model GLM-4.7-Flash --dataset deepsearchqa          --policy none
python run.py --model GLM-4.7-Flash --dataset browsecomp            --policy fixed --summarize_every_n_calls 6
python run.py --model GLM-4.7-Flash --dataset browsecomp-plus-clean --policy selfcompact --selfcheck_min_tokens 40000
```

Each `(question, rollout)` writes one `run_*.json` (prediction + `auto_judge` +
`debug_data`) under `output/<model>/<dataset>/<policy>/iter<k>/`; re-running
resumes. Other knobs: `--roll_out_count`, `--max_tokens` (context budget that
forces a final answer — set compaction thresholds relative to it),
`--api_bases` (KV-cache-sticky load balancing across endpoints).

## Score

```bash
python scripts/score.py output/GLM-4.7-Flash/browsecomp/selfcompact
```

Prints accuracy (per rollout and mean), prompt/completion tokens, number of
compressions, context length before each, and search/fetch counts.

## Layout

```
agent.py       ReactAgent: ReAct loop + 3 compaction policies
prompts.py     system prompt, FP rubric, summarize prompt
run.py         runner: rollouts -> run_*.json + auto_judge
utils.py       token counting, cost, tokenizer prep
evaluation/    LLM-as-judge scorers (browsecomp, deepsearchqa)
tools/         web search/visit (+ serve_search.py server), corpus search/get_document
searchers/     FAISS / BM25 retrievers for the corpus
scripts/       download_data.py, score.py
```

## Citation

If you use this code or method, please cite:

```bibtex
@misc{li2026selfcompactinglanguagemodelagents,
      title={Self-Compacting Language Model Agents},
      author={Tianjian Li and Jingyu Zhang and William Jurayj and Xi Wang and Chuanyang Jin and Mehrdad Farajtabar and Eric Nalisnick and Daniel Khashabi},
      year={2026},
      eprint={2606.23525},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2606.23525},
}
```

## Attribution

The agent scaffold, tools, retrievers, and evaluators are adapted from
[AggAgent](https://github.com/princeton-pli/AggAgent) (Princeton PLI). The
self-compaction policy and first-principles rubric are this project's
contribution. See [`NOTICE`](NOTICE); MIT [`LICENSE`](LICENSE).
