"""Prompt size of every language-model call.

Ollama cuts a prompt that is longer than ``num_ctx`` without raising an error,
so a batch that grows too long silently loses its first items. Each call site
passes the response here: the prompt token count (``prompt_eval_count``) is
appended to ``<output_dir>/llm_prompt_tokens.tsv``, and a call that reaches
``num_ctx`` is reported on the console. A run that makes no model call (all
answers cached) writes nothing.
"""
from __future__ import annotations

import time
from pathlib import Path

NUM_CTX = 8192
_LOG_NAME = "llm_prompt_tokens.tsv"

records: list[dict] = []  # this process's calls, for the console summary and the tests


def prompt_tokens(resp) -> int | None:
    n = resp.get("prompt_eval_count") if isinstance(resp, dict) else getattr(resp, "prompt_eval_count", None)
    return int(n) if n is not None else None


def record(resp, where: str, num_ctx: int = NUM_CTX, log_path: Path | None = None) -> None:
    n = prompt_tokens(resp)
    truncated = n is not None and n >= num_ctx
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "where": where, "prompt_tokens": n,
           "num_ctx": num_ctx, "truncated": truncated}
    records.append(rec)
    if truncated:
        print(f"  [llm_usage] {where}: prompt of {n} tokens reached num_ctx={num_ctx}; "
              f"Ollama has cut it, so the answer may miss items")
    try:
        if log_path is None:
            from .config import CONFIG
            log_path = CONFIG.resolve(CONFIG.output_dir) / _LOG_NAME
        new = not log_path.exists()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            if new:
                fh.write("time\twhere\tprompt_tokens\tnum_ctx\ttruncated\n")
            fh.write(f"{rec['time']}\t{where}\t{'' if n is None else n}\t{num_ctx}\t{int(truncated)}\n")
    except OSError as e:  # the log must never stop a run
        print(f"  [llm_usage] log write failed: {e}")
