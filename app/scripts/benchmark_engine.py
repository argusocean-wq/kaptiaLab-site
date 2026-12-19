"""Reproducible LAA engine benchmark + compatibility coverage measure.

Usage:
    python benchmark_engine.py MODEL.gguf [--tokens 64] [--prompt TEXT]
    python benchmark_engine.py --coverage [--limit 200]

Benchmark: greedy decode, fixed prompt, reports prefill/decode
token/s, execution path and hardware context as JSON.  Compare only
against numbers measured on the same machine; published LM Studio /
llama.cpp figures come from different hardware (see
docs/engine-compat-benchmark.md).

Coverage: queries the public Hugging Face API for the most-downloaded
GGUF repositories, classifies each by architecture name hints, and
reports download-weighted and unweighted support shares.  Unknown
architectures count as unsupported (conservative).  This measures
repository downloads, not distinct models or users.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import laa_engine as eng  # noqa: E402

# Name-hint classification, longest/most-specific first.  Mirrors
# hf_explore.architecture_hint; duplicated so this script is standalone.
_HINTS = (
    ("qwen3moe", ("qwen3-moe", "qwen3moe", "a3b", "a22b", "a35b")),
    ("qwen2moe", ("qwen2-moe", "qwen2moe", "a14b", "a57b")),
    ("qwen3", ("qwen3", "qwen-3")),
    ("qwen2", ("qwen2", "qwen-2", "qwq")),
    ("gemma3n", ("gemma-3n", "gemma3n")),
    ("gemma3", ("gemma-3", "gemma3")),
    ("gemma2", ("gemma-2", "gemma2")),
    ("gemma", ("gemma",)),
    ("phi3", ("phi-3", "phi-4", "phi3", "phi4")),
    ("deepseek2", ("deepseek-v2", "deepseek-v3", "deepseek-r1",
                   "deepseekv2", "deepseekv3")),
    ("gpt-oss", ("gpt-oss",)),
    ("llama4", ("llama-4", "llama4")),
    ("starcoder2", ("starcoder2",)),
    ("stablelm", ("stablelm", "stable-lm")),
    ("olmo2", ("olmo-2", "olmo2")),
    ("olmo", ("olmo",)),
    ("granite", ("granite",)),
    ("internlm2", ("internlm2", "internlm-2")),
    ("minicpm", ("minicpm",)),
    ("command-r", ("command-r", "command-a")),
    ("falcon", ("falcon",)),
    ("glm4", ("glm-4", "glm4", "glm-5", "glm5")),
    ("minimax", ("minimax",)),
    ("hunyuan", ("hy-mt", "hunyuan")),
    ("llama", ("llama", "mistral", "mixtral", "dolphin", "hermes",
               "vicuna", "smollm", "tinyllama", "yi-", "deepseek-r1-distill",
               "zephyr", "openchat", "solar", "nous", "codellama",
               "wizardlm", "orca", "stable-code", "phind", "deepseek-coder")),
)


def classify(repo_id: str, tags=None) -> str | None:
    haystack = (repo_id + " " + " ".join(tags or [])).lower()
    # R1 distills are llama/qwen arch, not deepseek2 MLA.
    if "distill" in haystack:
        if "qwen" in haystack:
            return "qwen2"
        return "llama"
    for arch, hints in _HINTS:
        if any(hint in haystack for hint in hints):
            return arch
    return None


def coverage(limit: int = 200) -> dict:
    query = urllib.parse.urlencode({
        "filter": "gguf", "sort": "downloads", "direction": -1,
        "limit": 1000})
    url = f"https://huggingface.co/api/models?{query}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "LocalAI-Agent/benchmark"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    rows = []
    for item in payload:
        if item.get("pipeline_tag") not in (None, "text-generation"):
            continue  # audio/image/embedding GGUF is not an LLM arch
        if len(rows) >= limit:
            break

        arch = classify(item.get("id", ""), item.get("tags"))
        rows.append({
            "id": item.get("id"), "downloads": int(item.get("downloads") or 0),
            "arch": arch,
            "supported": arch in eng.SUPPORTED_ARCHITECTURES,
        })
    total_dl = sum(r["downloads"] for r in rows)
    supported_dl = sum(r["downloads"] for r in rows if r["supported"])
    by_arch: dict[str, dict] = {}
    for row in rows:
        key = row["arch"] or "unknown"
        entry = by_arch.setdefault(
            key, {"repos": 0, "downloads": 0,
                  "supported": row["supported"]})
        entry["repos"] += 1
        entry["downloads"] += row["downloads"]
    return {
        "method": f"HF API top-{limit} GGUF repos by downloads "
                  "(text-generation only), "
                  "arch by name hints, unknown = unsupported",
        "repos": len(rows),
        "download_weighted_supported_pct":
            round(100.0 * supported_dl / total_dl, 2) if total_dl else 0,
        "classified_only_weighted_pct": round(
            100.0 * supported_dl / max(1, total_dl - sum(
                r["downloads"] for r in rows if r["arch"] is None)), 2),
        "unweighted_supported_pct":
            round(100.0 * sum(r["supported"] for r in rows) / len(rows), 2)
            if rows else 0,
        "by_arch": dict(sorted(by_arch.items(),
                               key=lambda kv: -kv[1]["downloads"])),
        "unsupported_top": [r for r in rows if not r["supported"]][:20],
    }


def benchmark(path: str, tokens: int, prompt: str,
              cache_budget_mb: int) -> dict:
    started = time.perf_counter()
    model = eng.LAAModel(path, context_length=1024,
                         cache_budget_mb=cache_budget_mb)
    load_s = time.perf_counter() - started
    try:
        ids = model.tokenizer.encode(
            prompt, add_bos=model.tokenizer.add_bos)
        model.reset()
        t0 = time.perf_counter()
        logits = model.forward(ids)
        t1 = time.perf_counter()
        generated = []
        for _ in range(tokens):
            token_id = int(logits.argmax())
            generated.append(token_id)
            if token_id == model.tokenizer.eos_id:
                break
            logits = model.forward([token_id])
        t2 = time.perf_counter()
        return {
            "model": Path(path).name,
            "arch": model.arch,
            "stats": model.stats(),
            "load_s": round(load_s, 3),
            "prompt_tokens": len(ids),
            "prefill_tok_s": round(len(ids) / (t1 - t0), 3),
            "decode_tok_s": round(len(generated) / (t2 - t1), 3)
            if t2 > t1 else None,
            "generated_ids": generated,
            "text": model.tokenizer.decode(generated),
            "hardware": {
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "python": platform.python_version(),
            },
        }
    finally:
        model.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--prompt", default="The capital of Taiwan is")
    parser.add_argument("--cache-budget-mb", type=int, default=2560)
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    if args.coverage:
        print(json.dumps(coverage(args.limit), ensure_ascii=False,
                         indent=2))
        return 0
    if not args.model:
        parser.error("model path required (or --coverage)")
    print(json.dumps(
        benchmark(args.model, args.tokens, args.prompt,
                  args.cache_budget_mb),
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
