"""Targeted evaluation of the strategy router on abstract / figurative queries.

Motivation: the deterministic router decides "is this abstract?" by exact keyword
matching. Earlier sweeps showed it misses paraphrased abstract queries (e.g.
"lost in an alien ocean"), which only the costly LLM router rescued. This test
uses prompts that are deliberately abstract but contain NONE of the router's
hardcoded keywords, and compares three routing strategies head-to-head:

  router_keyword   - deterministic router, keyword matching only
  router_embedding - deterministic router + embedding (semantic) matching
  router_llm       - deterministic router + LLM router for low-confidence cases

LLM reranking is disabled so the report isolates the routing decision and the
retrieved candidate set (less noise, faster). Look at `signal=` and `strategy=`:
the win condition for embedding routing is flipping `quality_plus_default`
(generic) into `abstract_profile_semantic` via `signal=embedding`, matching what
the LLM router does but without an LLM generation call.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / ".cache"

# Abstract / figurative prompts. Each is checked to contain none of the router's
# hardcoded abstract keywords, so keyword routing should fall through to the
# generic plan and embedding/LLM routing has a chance to do better.
PROMPTS = [
    "a game that feels like being lost in an alien ocean",
    "something that feels like a lonely road trip at night",
    "a game about quiet grief and slowly letting go",
    "I want to feel like a detective piecing together clues",
    "a game where the world slowly falls apart around you",
    "something dreamlike that is hard to put into words",
    "I want to feel like an outsider in a strange town",
    "a calm game to unwind with after a long day",
    "a game that makes you feel small in a vast universe",
    "I want to outwit my opponents with cleverness, not speed",
    "a haunting atmosphere that sticks with you afterwards",
    "building something from scratch and watching it come alive",
]

COMMON = {
    "RAGLOOKER_MAX_GAMES": "all",
    "RAGLOOKER_ENABLE_STRATEGY_ROUTER": "1",
    "RAGLOOKER_ENABLE_LLM_QUERY_PLANNING": "1",
    "RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION": "1",
    "RAGLOOKER_ENABLE_LLM_RERANK": "0",
    "RAGLOOKER_ENABLE_LLM_ANSWER": "0",
    "RAGLOOKER_ENABLE_TIMING_DIAGNOSTICS": "1",
    "RAGLOOKER_ENABLE_REVIEW_STATS": "1",
    "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
    "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "1",
    "RAGLOOKER_EMBEDDING_MODEL": "nomic-embed-text",
    "RAGLOOKER_EMBEDDING_BACKEND": "faiss",
    "RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT": "0.25",
    "RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE": "80",
    "RAGLOOKER_ENABLE_GAME_PROFILES": "0",
    "RAGLOOKER_OLLAMA_MODEL": "llama3.1:8b",
    "RAGLOOKER_OLLAMA_TEMPERATURE": "0.2",
    "RAGLOOKER_OLLAMA_TIMEOUT_SECONDS": "180",
}

MODES = {
    "router_keyword": {
        **COMMON,
        "RAGLOOKER_ENABLE_LLM_STRATEGY_ROUTER": "0",
        "RAGLOOKER_ENABLE_EMBEDDING_ROUTER": "0",
    },
    "router_embedding": {
        **COMMON,
        "RAGLOOKER_ENABLE_LLM_STRATEGY_ROUTER": "0",
        "RAGLOOKER_ENABLE_EMBEDDING_ROUTER": "1",
        # Contrastive margin scale: abstract prompts score ~+0.04..+0.16,
        # concrete ~-0.04..-0.10, so 0.0 is the separating threshold (matches
        # EMBEDDING_ROUTER_THRESHOLD default in recommender.py).
        "RAGLOOKER_EMBEDDING_ROUTER_THRESHOLD": "0.0",
    },
    "router_llm": {
        **COMMON,
        "RAGLOOKER_ENABLE_LLM_STRATEGY_ROUTER": "1",
        "RAGLOOKER_ENABLE_EMBEDDING_ROUTER": "0",
    },
}

CHILD_CODE = r"""
import json
from recommender import create_search_engine

prompts = json.loads(""" + repr(json.dumps(PROMPTS)) + r""")
engine = create_search_engine()
rows = []
for prompt in prompts:
    result = engine.search(prompt)
    meta = result.get("meta", {})
    strategy = meta.get("strategy_plan", {})
    rows.append({
        "prompt": prompt,
        "strategy": strategy.get("strategy"),
        "source": strategy.get("source"),
        "confidence": strategy.get("confidence"),
        "signal": strategy.get("profiles_signal_source"),
        "abstract_score": strategy.get("abstract_score"),
        "ranking_mode": meta.get("ranking_mode"),
        "timing_seconds": meta.get("timing_seconds"),
        "matches": [
            {"name": m.get("name"), "score": m.get("score")}
            for m in result.get("matches", [])
        ],
    })
print(json.dumps(rows, ensure_ascii=False))
"""


def run_mode(mode_name: str, config: dict[str, str]) -> list[dict]:
    env = os.environ.copy()
    env.update(config)
    completed = subprocess.run(
        [sys.executable, "-c", CHILD_CODE],
        cwd=BASE_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return [{"prompt": "__mode_error__", "error": completed.stderr.strip() or completed.stdout.strip()}]
    return json.loads(completed.stdout.strip().splitlines()[-1])


def format_report(results_by_mode: dict[str, list[dict]]) -> str:
    lines = [
        "RAGLooker Abstract-Query Router Comparison",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Modes: router_keyword (keyword only) | router_embedding (semantic) | router_llm (LLM router)",
        "LLM reranking disabled to isolate routing + retrieval. Win = generic plan -> abstract_profile_semantic.",
        "",
    ]
    # Compact routing matrix first.
    lines.append("ROUTING SUMMARY (strategy | signal | abstract_score)")
    for prompt in PROMPTS:
        lines.append("-" * 100)
        lines.append(f"PROMPT: {prompt}")
        for mode_name, rows in results_by_mode.items():
            row = next((r for r in rows if r.get("prompt") == prompt), None)
            if row is None or row.get("error"):
                err = row.get("error") if row else "no result"
                lines.append(f"  [{mode_name:16s}] ERROR: {str(err)[:160]}")
                continue
            lines.append(
                "  [{m:16s}] strategy={s:24s} signal={sig:8s} score={sc} conf={c} total={t}s".format(
                    m=mode_name,
                    s=str(row.get("strategy")),
                    sig=str(row.get("signal")),
                    sc=str(row.get("abstract_score")),
                    c=str(row.get("confidence")),
                    t=str((row.get("timing_seconds") or {}).get("total_search")),
                )
            )
    lines.append("")
    lines.append("=" * 100)
    lines.append("TOP-5 PER PROMPT PER MODE")
    for prompt in PROMPTS:
        lines.append("=" * 100)
        lines.append(f"PROMPT: {prompt}")
        for mode_name, rows in results_by_mode.items():
            row = next((r for r in rows if r.get("prompt") == prompt), None)
            lines.append(f"[{mode_name}]")
            if row is None or row.get("error"):
                lines.append(f"  ERROR: {str(row.get('error') if row else 'no result')[:200]}")
                continue
            for i, m in enumerate(row.get("matches", [])[:5], 1):
                lines.append(f"  {i}. {m.get('name')} | score={m.get('score')}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    results_by_mode = {}
    for mode_name, config in MODES.items():
        print(f"Running mode: {mode_name}", flush=True)
        results_by_mode[mode_name] = run_mode(mode_name, config)

    report = format_report(results_by_mode)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"router_abstract_comparison_{stamp}.txt"
    output_path.write_text(report, encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
