"""ReAct research agent with a pluggable context-compaction policy.

The agent runs a standard multi-turn ReAct loop (think -> call one tool -> read
result -> repeat) until it produces a final answer or exhausts its token / call
budget. The only thing that varies across the three policies is *when* the
conversation history is compressed into a summary that replaces it:

    policy="none"        Baseline. Never compress.
    policy="fixed"       Compress every N tool calls (fixed cadence).
    policy="selfcompact" Compress when the model's own first-principles rubric
                         says it is safe to (gated by round / token / period / cap).

Compression itself is identical for "fixed" and "selfcompact": the WebResummer
prompt is appended inline (so the server KV cache stays warm), the model writes a
summary, and the message list is reset to

    [system, user(question), assistant(summary), user(continue)].

The same model does the research, answers the rubric, and writes the summary —
there is never a separate judge or summarizer model.
"""

import asyncio
import copy
import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import litellm
from transformers import AutoTokenizer

from prompts import (
    CONTINUE_AFTER_SUMMARY,
    FINAL_MESSAGE,
    SELFCHECK_FIELDS,
    SELFCHECK_PROMPT,
    SUMMARIZE_PROMPT,
    SYSTEM_PROMPT,
    TRUNCATED_MESSAGE,
)
from evaluation import get_evaluator, get_task_instruction
from utils import compute_rollout_cost, prepare_messages_for_tokenization, store_token_length

# Tool registration happens on import (qwen_agent @register_tool decorators).
from tools.tool_search import Search
from tools.tool_visit import Visit
from tools.tool_search_bcp import SearchBCP
from tools.tool_get_document_bcp import GetDocumentBCP

WEB_TASKS = ("browsecomp", "deepsearchqa")
CORPUS_TASKS = ("browsecomp-plus", "browsecomp-plus-clean")


def parse_rubric(raw: str) -> Dict[str, Optional[str]]:
    """Extract Y/N answers for C1, C2, C3, N1 from the rubric response."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    answers: Dict[str, Optional[str]] = {f: None for f in SELFCHECK_FIELDS}
    for field in SELFCHECK_FIELDS:
        matches = list(re.finditer(rf"(?im)^\s*{field}\s*[:\.\)]\s*(.*)$", cleaned))
        if not matches:
            continue
        m = re.search(r"\b(Y(?:es)?|N(?:o)?)\b", matches[-1].group(1), re.IGNORECASE)
        if m:
            answers[field] = m.group(1)[0].upper()
    return answers


def first_principles_verdict(answers: Dict[str, Optional[str]]) -> Tuple[str, str]:
    """Apply the rule: COMPRESS iff C1=Y and C2=Y and C3=Y and N1=N."""
    if any(answers.get(f) is None for f in SELFCHECK_FIELDS):
        return "CONTINUE", "incomplete"
    if (answers["C1"] == "Y" and answers["C2"] == "Y"
            and answers["C3"] == "Y" and answers["N1"] == "N"):
        return "COMPRESS", "first_principles_pass"
    failed = [f for f in ("C1", "C2", "C3") if answers[f] != "Y"]
    if answers["N1"] == "Y":
        failed.append("N1=Y")
    return "CONTINUE", "fp_fail:" + ",".join(failed)


class ReactAgent:
    def __init__(self, llm: Optional[Dict] = None, **kwargs):
        self.llm_generate_cfg = llm["generate_cfg"] if llm else {}
        self.model_type = llm.get("model_type") if llm else None
        self.model_name = llm.get("model_name") if llm else None
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(llm["model"]) if llm else None
        except Exception as e:
            print(f"Warning: could not load tokenizer for {llm['model']}: {e}")
            self.tokenizer = None

        self.task = kwargs.get("task")
        self.max_llm_call_per_run = kwargs.get("max_llm_call_per_run", 100)
        self.max_tokens = kwargs.get("max_tokens", 108000)
        self.system_prompt = SYSTEM_PROMPT

        # --- compaction policy ---
        self.policy = kwargs.get("policy", "none")  # none | fixed | selfcompact
        # fixed: compress every N tool calls.
        self.summarize_every_n_calls = int(kwargs.get("summarize_every_n_calls", 6))
        # selfcompact gates.
        self.selfcheck_min_round = kwargs.get("selfcheck_min_round", 3)
        self.selfcheck_min_tokens = kwargs.get("selfcheck_min_tokens", 40000)
        self.selfcheck_cap = kwargs.get("selfcheck_cap", 1000)  # effectively unbounded; min_tokens/period bound frequency
        self.selfcheck_period = kwargs.get("selfcheck_period", 2)

        # --- tools per task ---
        if self.task in CORPUS_TASKS:
            self.tool_class = [SearchBCP(), GetDocumentBCP()]
        elif self.task in WEB_TASKS:
            self.tool_class = [Search(), Visit()]
        else:
            self.tool_class = []
        self.tool_map = {tool.name: tool for tool in self.tool_class}
        self.tool_description = [t.get_tool_definitions() for t in self.tool_map.values()]

    # ------------------------------------------------------------------ LLM I/O

    def _maybe_inline_reasoning_for_minimax(self, msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """MiniMax can drop prior-turn reasoning unless it is inlined into content."""
        if self.model_type != "minimax":
            return msgs
        out = []
        for m in msgs:
            if m.get("role") != "assistant":
                out.append(m)
                continue
            rc = (m.get("reasoning") or m.get("reasoning_content") or "").strip()
            if not rc:
                out.append(m)
                continue
            orig = m.get("content") or ""
            merged = (
                f"Internal reasoning before this action: {rc}\n\nResponse: {orig}"
                if orig else f"Internal reasoning before this action: {rc}"
            )
            mcopy = {k: v for k, v in m.items()
                     if k not in ("reasoning", "reasoning_content", "reasoning_details")}
            mcopy["content"] = merged
            out.append(mcopy)
        return out

    async def call_server(self, msgs: List[Dict[str, Any]], max_tries: int = 3,
                          no_tool_calls: bool = False,
                          tool_description: Optional[List[Dict[str, Any]]] = None,
                          extra_body_override: Optional[Dict[str, Any]] = None,
                          kwarg_overrides: Optional[Dict[str, Any]] = None) -> Union[Any, str]:
        kwargs = self.llm_generate_cfg.copy()
        kwargs["messages"] = self._maybe_inline_reasoning_for_minimax(msgs)
        if not no_tool_calls and tool_description:
            kwargs["tools"] = tool_description
        kwargs.setdefault("timeout", 1800)
        kwargs.setdefault("num_retries", 0)
        # Deep-merge the override into the base extra_body so per-call tweaks (e.g.
        # GLM enable_thinking=False on the probe) don't drop other base flags.
        if extra_body_override:
            merged_eb = dict(kwargs.get("extra_body", {}) or {})
            for k, v in extra_body_override.items():
                if isinstance(v, dict) and isinstance(merged_eb.get(k), dict):
                    merged_eb[k] = {**merged_eb[k], **v}
                else:
                    merged_eb[k] = v
            kwargs["extra_body"] = merged_eb
        if kwarg_overrides:
            kwargs.update(kwarg_overrides)
        # OpenAI-compatible endpoints reject parallel_tool_calls when no tools are
        # attached, so drop it on no-tool calls (probe / summarize / final answer).
        if "tools" not in kwargs:
            kwargs.pop("parallel_tool_calls", None)

        response = None
        for attempt in range(max_tries):
            try:
                response = await litellm.acompletion(**kwargs)
                msg = response.choices[0].message
                content = msg.content
                reasoning = msg.get("reasoning_content") or ""
                # Some providers nest reasoning under provider_specific_fields.
                if not (reasoning and reasoning.strip()):
                    psf = getattr(msg, "provider_specific_fields", None) or {}
                    rd = psf.get("reasoning_details") if isinstance(psf, dict) else None
                    if rd and isinstance(rd, list) and rd[0].get("text", "").strip():
                        reasoning = rd[0]["text"]
                        try:
                            msg.reasoning_content = reasoning
                        except Exception:
                            pass
                if (content and content.strip()) or (getattr(msg, "tool_calls", None)) \
                        or (reasoning and reasoning.strip()):
                    return response
            except Exception as e:
                print(f"Error: {e}")
            if attempt < max_tries - 1:
                await asyncio.sleep(min(2 ** attempt + random.uniform(0, 1), 30))
        return "Server error"

    def count_tokens(self, messages: List[Dict[str, Any]],
                     tool_description: Optional[List[Dict[str, Any]]] = None) -> int:
        if self.tokenizer is None:
            return len(json.dumps(messages, ensure_ascii=False)) // 4
        try:
            prepared = prepare_messages_for_tokenization(messages, self.model_type)
            apply_kwargs = {"tokenize": True, "add_generation_prompt": True}
            if tool_description is not None:
                apply_kwargs["tools"] = tool_description
            if self.model_type == "glm":
                apply_kwargs["chat_template_kwargs"] = {"enable_thinking": True, "clear_thinking": False}
            tokens = self.tokenizer.apply_chat_template(prepared, **apply_kwargs)
            return len(tokens) if isinstance(tokens, list) else len(tokens["input_ids"])
        except Exception:
            return len(self.tokenizer.encode(json.dumps(messages, ensure_ascii=False)))

    def sanitize_tool_name(self, tool_name: str) -> str:
        return tool_name.split('<|')[0].split('|>')[0].strip()

    def answer_in_content(self, content) -> bool:
        if not content:
            return False
        return "Answer:" in content or "Answer**" in content or "Exact Answer" in content

    async def custom_call_tool(self, tool_name: str, tool_args: dict, **kwargs):
        if tool_name in self.tool_map:
            return await self.tool_map[tool_name].call(tool_args, **kwargs)
        return f"Error: Tool {tool_name} not found"

    async def add_auto_judge(self, result, item):
        prediction = result.get("prediction", "") or ""
        evaluator = get_evaluator(self.task)
        try:
            if not prediction:
                judge = await evaluator.compute_score(prediction="", item=item, error=True,
                                                      err_msg="No prediction found")
            else:
                judge = await evaluator.compute_score(prediction, item)
        except Exception as e:
            judge = await evaluator.compute_score(prediction="", item=item, error=True,
                                                  err_msg=f"Error: {e}")
        return {"auto_judge": judge, **result}

    # --------------------------------------------------------------- compaction

    async def run_selfcheck(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Probe the first-principles rubric and parse the C1..N1 verdict.

        The rubric is appended as a single trailing **user** message to the full,
        unchanged trajectory (same system prompt + history as the main loop). That
        keeps the entire prefix byte-identical to the research call, so the server's
        KV prefix cache is reused and only the short rubric turn is uncached.

        The probe runs with NO tools attached (`no_tool_calls=True`), so it cannot
        emit a tool call, and it does not advance `iteration`, so it does not spend
        the tool-call budget. It is computed on a local list and never persisted to
        the real `messages`, so the research trail is unaffected.
        """
        probe = messages + [{"role": "user", "content": SELFCHECK_PROMPT}]
        # Probe sampling: pin top_k=40. For GLM also disable thinking — thinking-on
        # at long context loops in <think> and never emits the C1..N1 verdict.
        extra_body = {"top_k": 40}
        if self.model_type == "glm":
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        response = await self.call_server(probe, no_tool_calls=True, extra_body_override=extra_body)
        if isinstance(response, str):
            return {"verdict": "CONTINUE", "reason": "probe_error", "answers": {}, "raw": response}
        raw = (response.choices[0].message.get("content") or "").strip()
        answers = parse_rubric(raw)
        verdict, reason = first_principles_verdict(answers)
        return {"verdict": verdict, "reason": reason, "answers": answers, "raw": raw, "response": response}

    async def summarize(self, messages: List[Dict[str, Any]], question: str,
                        prefix_messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str, Any]:
        """Compress `messages` into a summary and return the reset message list.

        The summarize prompt is appended as a single trailing **user** message to the
        full, unchanged trajectory, so the whole prefix matches the research call and
        the server's KV prefix cache is reused (only the summarize turn is uncached).
        The call runs with NO tools attached (`no_tool_calls=True`) and does not
        advance `iteration`, so it spends no tool-call budget. On success the new
        message list is [system, user(question), assistant(summary), user(continue)].
        """
        sum_messages = messages + [{
            "role": "user",
            "content": f"{SUMMARIZE_PROMPT}\n\nQuestion being researched: {question}",
        }]
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if self.model_type == "glm" else None
        # GLM disables thinking here, so a small budget is plenty; other models may
        # emit a long <think> before the summary, so reserve more room.
        sum_max_tokens = 8192 if self.model_type == "glm" else 65536
        overrides = {"max_tokens": sum_max_tokens, "timeout": 1200}

        response, summary = None, ""
        for attempt in range(3):
            response = await self.call_server(sum_messages, no_tool_calls=True,
                                              extra_body_override=extra_body,
                                              kwarg_overrides=overrides)
            if isinstance(response, str):
                print(f"  [summarize] attempt {attempt + 1}/3 failed: {response}")
            else:
                msg = response.choices[0].message
                raw = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
                raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
                m = re.search(r"<summary>\s*(.*?)\s*</summary>", raw, flags=re.DOTALL | re.IGNORECASE)
                summary = m.group(1).strip() if m else raw
                if summary:
                    break
                print(f"  [summarize] attempt {attempt + 1}/3: empty content")
            if attempt < 2:
                await asyncio.sleep(min(2 ** attempt, 8))

        if not summary:
            return messages, "", response
        new_messages = copy.deepcopy(prefix_messages)
        new_messages.append({"role": "assistant", "content": f"Here is my research so far:\n{summary}"})
        new_messages.append({"role": "user", "content": CONTINUE_AFTER_SUMMARY})
        return new_messages, summary, response

    # ------------------------------------------------------------------- run

    async def _run(self, data: dict) -> dict:
        question = data["item"]["question"]
        instruction = get_task_instruction(self.task)
        suffix = f"\n\n{instruction}" if instruction else ""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question + suffix},
        ]
        prefix_messages = copy.deepcopy(messages)

        debug_data = {
            "token_lengths_each_step": [],
            "tool_usage": {},
            "full_messages": [{**m, "iteration": 0} for m in messages],
            "summarize_count": 0,
            "max_tokens": self.max_tokens,
            "policy": self.policy,
            "selfcheck_events": [],
            "summarize_events": [],
        }

        iteration = 0
        total_summarizations = 0
        last_probe_iter = None
        termination = "unknown"
        t_start = asyncio.get_event_loop().time()

        while True:
            iteration += 1
            response = await self.call_server(messages, tool_description=self.tool_description)
            store_token_length(debug_data, iteration, response)

            if isinstance(response, str):
                err = {"role": "assistant", "content": response}
                messages.append(err)
                debug_data["full_messages"].append({**err, "iteration": iteration})
                termination = "error"
                break

            assistant_message = response.choices[0].message
            content = (assistant_message.get("content") or "").strip()
            message_dict = {"role": "assistant", "content": content}
            reasoning = (assistant_message.get("reasoning_content") or "").strip()
            if reasoning:
                message_dict["reasoning"] = reasoning
            raw_response = response.model_dump() if hasattr(response, "model_dump") else str(response)

            tool_calls = assistant_message.get("tool_calls") or []
            if tool_calls:
                tc = tool_calls[0]  # one tool at a time
                message_dict["tool_calls"] = [{
                    "id": tc.id, "type": "function",
                    "function": {"name": self.sanitize_tool_name(tc.function.name),
                                 "arguments": tc.function.arguments},
                }]
                messages.append(message_dict)
                debug_data["full_messages"].append({**message_dict, "iteration": iteration, "raw_response": raw_response})

                tool_name = self.sanitize_tool_name(tc.function.name)
                try:
                    tool_args = json.loads(tc.function.arguments)
                    result = await self.custom_call_tool(tool_name, tool_args)
                    result = json.dumps(result, ensure_ascii=False)
                    debug_data["tool_usage"][tool_name] = debug_data["tool_usage"].get(tool_name, 0) + 1
                except Exception as e:
                    print(e)
                    result = ('Error: Tool call is not a valid JSON. Tool call must contain a '
                              'valid "name" and "arguments" field')
                tool_message = {"role": "tool", "tool_call_id": tc.id, "name": tool_name, "content": result}
                messages.append(tool_message)
                debug_data["full_messages"].append({**tool_message, "iteration": iteration})
            else:
                messages.append(message_dict)
                debug_data["full_messages"].append({**message_dict, "iteration": iteration, "raw_response": raw_response})
                if content or not reasoning:
                    termination = "no_tool_call"
                    break

            token_count = self.count_tokens(messages, tool_description=self.tool_description)

            # --- compaction (only right after a tool round) ---
            if tool_calls and token_count < self.max_tokens and iteration < self.max_llm_call_per_run:
                fire, reason, last_probe_iter = await self._decide_compaction(
                    iteration, token_count, total_summarizations, last_probe_iter, debug_data, messages)
                if fire:
                    tokens_before = token_count
                    new_messages, summary, sum_response = await self.summarize(
                        messages, question, prefix_messages)
                    if summary:
                        store_token_length(debug_data, iteration, sum_response)
                        messages = new_messages
                        tokens_after = self.count_tokens(messages, tool_description=self.tool_description)
                        total_summarizations += 1
                        debug_data["summarize_count"] += 1
                        debug_data["summarize_events"].append({
                            "iteration": iteration, "tokens_before": tokens_before,
                            "tokens_after": tokens_after, "summary": summary, "triggered_by": reason,
                        })
                        debug_data["full_messages"].append({
                            "role": "system", "type": "summarize", "iteration": iteration,
                            "content": f"[{reason}] iter={iteration} tokens {tokens_before:,} -> {tokens_after:,}",
                            "summary": summary,
                        })
                        print(f"  [{self.policy}] compressed {tokens_before:,} -> {tokens_after:,} "
                              f"tokens (iter {iteration}, {reason})")
                        continue

            # --- budget exhausted: force a final answer ---
            if token_count >= self.max_tokens or iteration >= self.max_llm_call_per_run:
                messages[-1]["content"] = TRUNCATED_MESSAGE
                debug_data["full_messages"][-1]["content"] = TRUNCATED_MESSAGE
                messages.append({"role": "user", "content": FINAL_MESSAGE})
                debug_data["full_messages"].append({"role": "user", "content": FINAL_MESSAGE, "iteration": iteration})
                final_eb = {"chat_template_kwargs": {"enable_thinking": False}} if self.model_type == "glm" else None
                response = await self.call_server(messages, no_tool_calls=True,
                                                  extra_body_override=final_eb,
                                                  kwarg_overrides={"max_tokens": 16384})
                store_token_length(debug_data, iteration, response)
                raw_response = response.model_dump() if hasattr(response, "model_dump") else str(response)
                if isinstance(response, str):
                    message_dict = {"role": "assistant", "content": response}
                else:
                    am = response.choices[0].message
                    content = (am.get("content") or "").strip()
                    reasoning = (am.get("reasoning_content") or "").strip()
                    message_dict = {"role": "assistant", "content": content or reasoning}
                    if reasoning:
                        message_dict["reasoning"] = reasoning
                messages.append(message_dict)
                debug_data["full_messages"].append({**message_dict, "iteration": iteration, "raw_response": raw_response})
                termination = "max_exceed"
                break

        elapsed = asyncio.get_event_loop().time() - t_start
        prediction = messages[-1]["content"]
        if self.answer_in_content(prediction):
            termination = "answer"
        result = {
            "question": data["item"].get("question", ""),
            "instance": data["item"],
            "prediction": prediction,
            "termination": termination,
            "time": elapsed,
            "cost": compute_rollout_cost(debug_data, self.model_name, self.task),
            "messages": messages,
            "debug_data": debug_data,
        }
        return await self.add_auto_judge(result, data["item"])

    async def _decide_compaction(self, iteration: int, token_count: int, total_summarizations: int,
                                 last_probe_iter: Optional[int], debug_data: dict,
                                 messages: List[Dict[str, Any]]) -> Tuple[bool, str, Optional[int]]:
        """Decide whether to compress now, per the active policy.

        Returns (fire, reason, last_probe_iter). ``last_probe_iter`` is a per-run
        local (threaded in and out) — never instance state, because one agent
        instance serves many concurrent rollouts. "selfcompact" is the only branch
        that makes an extra LLM call (the rubric probe), and only after its cheap
        gates pass; the period gate spaces out *probes*, so last_probe_iter is
        advanced whenever a probe runs.
        """
        if self.policy == "none":
            return False, "", last_probe_iter

        if self.policy == "fixed":
            tool_call_count = sum(debug_data["tool_usage"].values())
            calls_since_last = tool_call_count - total_summarizations * self.summarize_every_n_calls
            if calls_since_last >= self.summarize_every_n_calls:
                return True, f"fixed:every_{self.summarize_every_n_calls}_calls", last_probe_iter
            return False, "", last_probe_iter

        if self.policy == "selfcompact":
            gate_round = iteration >= self.selfcheck_min_round
            gate_tokens = token_count >= self.selfcheck_min_tokens
            gate_cap = total_summarizations < self.selfcheck_cap
            gate_period = (last_probe_iter is None
                           or (iteration - last_probe_iter) >= self.selfcheck_period)
            if not (gate_round and gate_tokens and gate_cap and gate_period):
                return False, "", last_probe_iter
            last_probe_iter = iteration
            sc = await self.run_selfcheck(messages)
            if "response" in sc:
                store_token_length(debug_data, iteration, sc["response"])
            debug_data["selfcheck_events"].append({
                "iteration": iteration, "verdict": sc["verdict"], "reason": sc.get("reason", ""),
                "answers": sc.get("answers", {}), "raw": sc.get("raw", ""),
                "token_count_at_probe": token_count,
            })
            print(f"  [selfcompact] iter={iteration} tokens={token_count:,} "
                  f"verdict={sc['verdict']} reason={sc.get('reason', '')} answers={sc.get('answers', {})}")
            return sc["verdict"] == "COMPRESS", f"selfcheck:{sc.get('reason', '')}", last_probe_iter

        return False, "", last_probe_iter
