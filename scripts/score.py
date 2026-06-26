"""Aggregate run_*.json files into accuracy + cost/compaction statistics.

Usage
-----
python scripts/score.py output/GLM-4.7-Flash/browsecomp/selfcompact

Reports, per the run directory (which contains iter1/, iter2/, ... subdirs):
  * accuracy per rollout and averaged across rollouts
  * average prompt / completion tokens per question
  * average number of compressions, and context length right before each
  * average number of search / fetch tool calls
"""

import glob
import json
import os
import sys
from collections import defaultdict


def is_correct(data) -> float:
    aj = data.get("auto_judge", {})
    dataset = data.get("metadata", {}).get("dataset", "")
    if dataset == "deepsearchqa":
        return 1.0 if aj.get("all_correct") is True else 0.0
    return 1.0 if aj.get("correctness") == "correct" else 0.0


def token_totals(debug_data):
    prompt = completion = 0
    for step in debug_data.get("token_lengths_each_step", []):
        prompt += step.get("input_tokens") or 0
        completion += step.get("output_tokens") or 0
    return prompt, completion


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def main(run_dir):
    iter_dirs = sorted(glob.glob(os.path.join(run_dir, "iter*")))
    if not iter_dirs:
        # Allow pointing directly at a directory of run_*.json files.
        iter_dirs = [run_dir]

    per_iter_acc = {}
    agg = defaultdict(list)
    model = dataset = policy = ""

    for d in iter_dirs:
        accs = []
        for path in glob.glob(os.path.join(d, "run_*.json")):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("error"):
                accs.append(0.0)
                continue
            meta = data.get("metadata", {})
            model = meta.get("model", model)
            dataset = meta.get("dataset", dataset)
            policy = meta.get("policy", policy)
            dbg = data.get("debug_data", {})
            accs.append(is_correct(data))
            prompt, completion = token_totals(dbg)
            agg["prompt_tokens"].append(prompt)
            agg["completion_tokens"].append(completion)
            agg["n_summaries"].append(dbg.get("summarize_count", 0))
            for ev in dbg.get("summarize_events", []):
                agg["len_before_sum"].append(ev.get("tokens_before", 0))
            tu = dbg.get("tool_usage", {})
            agg["n_search"].append(tu.get("search", 0))
            agg["n_fetch"].append(tu.get("get_document", 0) + tu.get("visit", 0))
        if accs:
            per_iter_acc[os.path.basename(d)] = mean(accs)

    print(f"model={model}  dataset={dataset}  policy={policy}")
    print("-" * 60)
    for name, acc in per_iter_acc.items():
        print(f"  {name:20s} accuracy = {100 * acc:.2f}%")
    if per_iter_acc:
        print(f"  {'MEAN':20s} accuracy = {100 * mean(list(per_iter_acc.values())):.2f}%")
    print("-" * 60)
    print(f"  avg prompt tokens / q     = {mean(agg['prompt_tokens']):,.0f}")
    print(f"  avg completion tokens / q = {mean(agg['completion_tokens']):,.0f}")
    print(f"  avg # compressions / q    = {mean(agg['n_summaries']):.2f}")
    print(f"  avg ctx len before comp   = {mean(agg['len_before_sum']):,.0f}")
    print(f"  avg # search / q          = {mean(agg['n_search']):.2f}")
    print(f"  avg # fetch / q           = {mean(agg['n_fetch']):.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
