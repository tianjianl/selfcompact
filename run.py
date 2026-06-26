"""Run the SelfCompact research agent over a benchmark.

Examples
--------
# Baseline (no compaction) on DeepSearchQA
python run.py --model GLM-4.7-Flash --dataset deepsearchqa --policy none

# Fixed-cadence compaction (every 6 tool calls) on BrowseComp
python run.py --model GLM-4.7-Flash --dataset browsecomp --policy fixed \
    --summarize_every_n_calls 6

# SelfCompact (first-principles rubric) on BrowseComp-Plus
python run.py --model GLM-4.7-Flash --dataset browsecomp-plus-clean --policy selfcompact \
    --selfcheck_min_tokens 40000

The model is served OpenAI-compatibly (e.g. local vLLM at --api_base). Each
rollout writes one run_*.json (prediction + auto_judge + debug_data) into
<output_dir>/iter<k>/. Re-running resumes: already-scored questions are skipped.
"""

import argparse
import asyncio
import hashlib
import json
import os
import uuid
from datetime import datetime

from tqdm import tqdm

from agent import ReactAgent
from evaluation import get_evaluator

DATASETS = ["browsecomp", "browsecomp-plus-clean", "deepsearchqa"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Model path / name (basename used for tokenizer + cost lookup).")
    p.add_argument("--dataset", default="browsecomp", choices=DATASETS)
    p.add_argument("--policy", default="selfcompact", choices=["none", "fixed", "selfcompact"],
                   help="Compaction policy: none (baseline), fixed (every N tool calls), selfcompact (FP rubric).")
    p.add_argument("--output_dir", default="", help="Default: output/{model}/{dataset}/{policy}")
    p.add_argument("--dataset_path", default=None, help="Override path to the dataset JSONL (default: data/{dataset}.jsonl).")
    p.add_argument("--roll_out_count", type=int, default=4, help="Rollouts per question.")
    p.add_argument("--max_workers", type=int, default=20)
    p.add_argument("--max_instances", type=int, default=None, help="Cap number of questions (after slicing).")
    p.add_argument("--first_n_items", type=int, default=None, help="Keep only the first N questions.")

    # Serving / sampling
    p.add_argument("--api_base", default="http://localhost:8000/v1")
    p.add_argument("--api_bases", default=None,
                   help="Comma-separated API bases for client-side load balancing. Each question is hash-pinned "
                        "to one base so its KV prefix cache stays warm across a rollout.")
    p.add_argument("--api_key", default="EMPTY")
    p.add_argument("--litellm_model", default=None, help="Override the litellm model string (e.g. openai/gpt-5.1).")
    p.add_argument("--tokenizer_model", default=None, help="HF model for the tokenizer if it differs from --model.")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--num_retries", type=int, default=0)

    # Budgets
    p.add_argument("--max_llm_call_per_run", type=int, default=100)
    p.add_argument("--max_tokens", type=int, default=108000,
                   help="Context budget; crossing it forces a final answer.")

    # policy=fixed
    p.add_argument("--summarize_every_n_calls", type=int, default=6)
    # policy=selfcompact
    p.add_argument("--selfcheck_min_round", type=int, default=3, help="Only probe the rubric after this iteration.")
    p.add_argument("--selfcheck_min_tokens", type=int, default=40000, help="Only probe once context reaches this many tokens.")
    p.add_argument("--selfcheck_cap", type=int, default=1000,
                   help="Max compressions per trajectory (effectively unbounded).")
    p.add_argument("--selfcheck_period", type=int, default=2, help="Minimum iterations between rubric probes.")
    return p.parse_args()


def build_llm_cfg(args, model_name):
    generate_cfg = {
        "model": args.litellm_model or f"hosted_vllm/{model_name}",
        "max_tokens": 10000,
        "parallel_tool_calls": False,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "api_key": args.api_key,
        "num_retries": args.num_retries,
    }
    if not args.litellm_model or args.litellm_model.startswith("openai/"):
        generate_cfg["api_base"] = args.api_base

    llm_cfg = {
        "model": args.tokenizer_model or args.model,
        "model_name": model_name,
        "generate_cfg": generate_cfg,
    }
    m = args.model.lower()
    if "glm" in m:
        llm_cfg["model_type"] = "glm"
        generate_cfg["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True, "clear_thinking": False}}
    elif "qwen" in m:
        llm_cfg["model_type"] = "qwen"
        generate_cfg["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
    elif "minimax" in m:
        llm_cfg["model_type"] = "minimax"
        generate_cfg["extra_body"] = {"reasoning_split": True}
    elif "deepseek" in m:
        llm_cfg["model_type"] = "deepseek"
        generate_cfg["extra_body"] = {"reasoning": {"enabled": True}}
    else:
        llm_cfg["model_type"] = None
    return llm_cfg


def load_items(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def question_of(item):
    """All three datasets store the prompt under 'problem'."""
    return (item.get("problem") or "").strip()


def get_score(data, dataset):
    aj = data.get("auto_judge", {})
    if dataset == "deepsearchqa":
        return 1.0 if aj.get("all_correct") is True else 0.0
    return 1.0 if aj.get("correctness") == "correct" else 0.0


def main():
    args = parse_args()
    model_name = os.path.basename(args.model.rstrip("/"))
    dataset = args.dataset
    dataset_path = args.dataset_path or f"data/{dataset}.jsonl"
    output_dir = args.output_dir or f"output/{model_name}/{dataset}/{args.policy}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Model: {model_name} | Dataset: {dataset} | Policy: {args.policy}")
    print(f"Dataset path: {dataset_path}")
    print(f"Output dir: {output_dir}")

    items = load_items(dataset_path)
    if args.first_n_items is not None:
        items = items[: args.first_n_items]
    for item in items:
        item["question"] = question_of(item)
    items = [it for it in items if it["question"]]
    if args.max_instances is not None:
        items = items[: args.max_instances]
    print(f"Questions: {len(items)}")

    # Per-rollout output dirs + resume set.
    rollout_dirs, processed = {}, {}
    for k in range(1, args.roll_out_count + 1):
        d = os.path.join(output_dir, f"iter{k}")
        os.makedirs(d, exist_ok=True)
        rollout_dirs[k] = d
        done = set()
        for fn in os.listdir(d):
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(d, fn), encoding="utf-8") as f:
                        data = json.load(f)
                    if "question" in data and "error" not in data:
                        done.add(data["question"].strip())
                except (json.JSONDecodeError, FileNotFoundError):
                    pass
        processed[k] = done

    # Build agent(s). One per API base when load-balancing.
    agent_kwargs = dict(
        task=dataset,
        policy=args.policy,
        max_llm_call_per_run=args.max_llm_call_per_run,
        max_tokens=args.max_tokens,
        summarize_every_n_calls=args.summarize_every_n_calls,
        selfcheck_min_round=args.selfcheck_min_round,
        selfcheck_min_tokens=args.selfcheck_min_tokens,
        selfcheck_cap=args.selfcheck_cap,
        selfcheck_period=args.selfcheck_period,
    )
    llm_cfg = build_llm_cfg(args, model_name)
    api_bases = [u.strip() for u in args.api_bases.split(",")] if args.api_bases else None
    if api_bases and len(api_bases) > 1:
        agents = []
        for ab in api_bases:
            cfg = json.loads(json.dumps(llm_cfg))  # deep copy
            if not args.litellm_model or args.litellm_model.startswith("openai/"):
                cfg["generate_cfg"]["api_base"] = ab
            agents.append(ReactAgent(llm=cfg, **agent_kwargs))
        print(f"Load-balancing across {len(agents)} API bases.")
    else:
        agents = [ReactAgent(llm=llm_cfg, **agent_kwargs)]

    run_metadata = {
        "model": args.model, "dataset": dataset, "policy": args.policy,
        "roll_out_count": args.roll_out_count, "max_tokens": args.max_tokens,
        "max_llm_call_per_run": args.max_llm_call_per_run,
    }

    tasks = []
    for k in range(1, args.roll_out_count + 1):
        for item in items:
            if item["question"] not in processed[k]:
                tasks.append({"item": item.copy(), "rollout_idx": k})

    if not tasks:
        print("All rollouts already complete.")
        return

    asyncio.run(process(tasks, agents, args, dataset, rollout_dirs, run_metadata))
    print("\nAll rollouts completed!")


async def process(tasks, agents, args, dataset, rollout_dirs, run_metadata):
    semaphore = asyncio.Semaphore(args.max_workers)
    scores = {}

    async def run_one(task):
        async with semaphore:
            pid = str(task["item"].get("problem_id") or task["item"]["question"])
            agent = agents[int(hashlib.sha1(pid.encode()).hexdigest(), 16) % len(agents)]
            try:
                result = await asyncio.wait_for(agent._run(task), timeout=10800.0)
                return task, result, None
            except asyncio.TimeoutError:
                return task, None, "timeout"
            except Exception as exc:
                return task, None, exc

    async def write(task, result, error):
        k = task["rollout_idx"]
        path = os.path.join(rollout_dirs[k],
                            f"run_{datetime.utcnow():%Y%m%dT%H%M%S%fZ}_{uuid.uuid4().hex[:8]}.json")
        if error is not None:
            evaluator = get_evaluator(dataset)
            data = {
                "metadata": run_metadata, "question": task["item"]["question"],
                "instance": task["item"], "rollout_idx": k, "error": str(error),
                "prediction": "[Failed]", "messages": [],
                "auto_judge": await evaluator.compute_score(prediction="", item=task["item"],
                                                            error=True, err_msg=str(error)),
                "termination": "error",
            }
            scores.setdefault(k, []).append(0.0)
        else:
            data = {"metadata": run_metadata, **result}
            scores.setdefault(k, []).append(get_score(result, dataset))
        await asyncio.to_thread(_write_json, path, data)

    by_rollout = {}
    for t in tasks:
        by_rollout.setdefault(t["rollout_idx"], []).append(t)

    for k in sorted(by_rollout):
        rollout_tasks = by_rollout[k]
        print(f"\n=== Rollout {k} ({len(rollout_tasks)} tasks) ===")
        coros = [run_one(t) for t in rollout_tasks]
        for coro in tqdm(asyncio.as_completed(coros), total=len(rollout_tasks), desc=f"Rollout {k}"):
            task, result, error = await coro
            await write(task, result, error)
        s = scores.get(k, [])
        print(f"=== Rollout {k} score: {100 * sum(s) / len(s):.2f}% ({len(s)} items) ===" if s
              else f"=== Rollout {k}: no items ===")


def _write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
