from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / ".cache"


PROMPTS = [
    "a popular basketball game",
    "a football game most people would know",
    "I want to use my batmobile",
    "car football",
    "I want something mentally demanding, not based on fast reflexes",
    "I want a game where I can run a restaurant and slowly expand it",
    "a game where I can build weird machines and test them",
    "a game where I manage a football club instead of playing matches",
    "I want a game that feels like being lost in an alien ocean.",
    "Give me a game where I can solve murders without much combat.",
    "I want a game where I can build a spaceship from parts and test if it works.",
    "I want a relaxing game about fishing with progression.",
    "Give me a game where I can command a squad of soldiers turn by turn.",
    "I want a game where I can survive in winter and manage scarce resources.",
]


COMMON_LLM_CONFIG = {
    "RAGLOOKER_MAX_GAMES": "all",
    "RAGLOOKER_ENABLE_LLM_QUERY_PLANNING": "1",
    "RAGLOOKER_ENABLE_LLM_RERANK": "1",
    "RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT": "12",
    "RAGLOOKER_ENABLE_LLM_ANSWER": "0",
    "RAGLOOKER_ENABLE_TIMING_DIAGNOSTICS": "1",
    "RAGLOOKER_OLLAMA_MODEL": "llama3.1:8b",
    "RAGLOOKER_OLLAMA_TEMPERATURE": "0.2",
    "RAGLOOKER_OLLAMA_TIMEOUT_SECONDS": "180",
}


MODES = {
    "quality_baseline": {
        **COMMON_LLM_CONFIG,
        "RAGLOOKER_ENABLE_STRATEGY_ROUTER": "0",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "0",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_GAME_PROFILES": "0",
        "RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION": "0",
    },
    "quality_plus": {
        **COMMON_LLM_CONFIG,
        "RAGLOOKER_ENABLE_STRATEGY_ROUTER": "0",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "1",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "1",
        "RAGLOOKER_EMBEDDING_MODEL": "nomic-embed-text",
        "RAGLOOKER_EMBEDDING_BACKEND": "faiss",
        "RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT": "0.25",
        "RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE": "80",
        "RAGLOOKER_ENABLE_GAME_PROFILES": "0",
        "RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION": "0",
    },
    "router_deterministic": {
        **COMMON_LLM_CONFIG,
        "RAGLOOKER_ENABLE_STRATEGY_ROUTER": "1",
        "RAGLOOKER_ENABLE_LLM_STRATEGY_ROUTER": "0",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "1",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "1",
        "RAGLOOKER_EMBEDDING_MODEL": "nomic-embed-text",
        "RAGLOOKER_EMBEDDING_BACKEND": "faiss",
        "RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT": "0.25",
        "RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE": "80",
        "RAGLOOKER_ENABLE_GAME_PROFILES": "0",
        "RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION": "1",
    },
    "router_llm": {
        **COMMON_LLM_CONFIG,
        "RAGLOOKER_ENABLE_STRATEGY_ROUTER": "1",
        "RAGLOOKER_ENABLE_LLM_STRATEGY_ROUTER": "1",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "1",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "1",
        "RAGLOOKER_EMBEDDING_MODEL": "nomic-embed-text",
        "RAGLOOKER_EMBEDDING_BACKEND": "faiss",
        "RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT": "0.25",
        "RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE": "80",
        "RAGLOOKER_ENABLE_GAME_PROFILES": "0",
        "RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION": "1",
    },
    "router_profiles": {
        **COMMON_LLM_CONFIG,
        "RAGLOOKER_ENABLE_STRATEGY_ROUTER": "1",
        "RAGLOOKER_ENABLE_LLM_STRATEGY_ROUTER": "1",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "1",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "1",
        "RAGLOOKER_EMBEDDING_MODEL": "nomic-embed-text",
        "RAGLOOKER_EMBEDDING_BACKEND": "faiss",
        "RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT": "0.25",
        "RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE": "80",
        "RAGLOOKER_ENABLE_GAME_PROFILES": "1",
        "RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION": "1",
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
    plan = meta.get("query_plan", {})
    strategy = meta.get("strategy_plan", {})
    rows.append({
        "prompt": prompt,
        "strategy": strategy,
        "ranking_mode": meta.get("ranking_mode"),
        "query_planning_mode": meta.get("query_planning_mode"),
        "candidate_route_counts": meta.get("candidate_route_counts"),
        "timing_seconds": meta.get("timing_seconds"),
        "intent_type": plan.get("intent_type"),
        "implied_domains": plan.get("implied_domains"),
        "suggested_title_terms": plan.get("suggested_title_terms"),
        "matches": [
            {
                "name": match.get("name"),
                "score": match.get("score"),
                "route_evidence": match.get("route_evidence"),
            }
            for match in result.get("matches", [])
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
        return [
            {
                "prompt": "__mode_error__",
                "mode": mode_name,
                "error": completed.stderr.strip() or completed.stdout.strip(),
            }
        ]
    output = completed.stdout.strip().splitlines()[-1]
    return json.loads(output)


def format_report(results_by_mode: dict[str, list[dict]]) -> str:
    lines = [
        "RAGLooker Strategy Router Comparison",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Evaluation note: LLM answer generation is disabled so the comparison focuses on routing, retrieval, and reranking.",
        "",
        "Modes:",
        "- quality_baseline: clean LLM planning/reranking, no embeddings/profiles/concept expansion",
        "- quality_plus: quality baseline plus review stats and FAISS embeddings",
        "- router_deterministic: query-level deterministic router over quality-plus features",
        "- router_llm: deterministic router plus LLM router for lower-confidence cases",
        "- router_profiles: router_llm with game profiles available",
        "",
    ]

    for prompt in PROMPTS:
        lines.extend(["=" * 100, f"PROMPT: {prompt}", ""])
        for mode_name, rows in results_by_mode.items():
            row = next((item for item in rows if item.get("prompt") == prompt), None)
            lines.append(f"[{mode_name}]")
            if row is None:
                lines.extend(["No result recorded.", ""])
                continue
            if row.get("error"):
                lines.extend([f"ERROR: {row['error']}", ""])
                continue

            strategy = row.get("strategy") or {}
            timing = row.get("timing_seconds") or {}
            lines.append(
                "strategy={strategy} | source={source} | confidence={confidence} | total={total}s".format(
                    strategy=strategy.get("strategy"),
                    source=strategy.get("source"),
                    confidence=strategy.get("confidence"),
                    total=timing.get("total_search"),
                )
            )
            lines.append(
                "planning={planning} | ranking={ranking} | routes={routes}".format(
                    planning=row.get("query_planning_mode"),
                    ranking=row.get("ranking_mode"),
                    routes=row.get("candidate_route_counts"),
                )
            )
            lines.append(
                "intent={intent} | domains={domains} | suggestions={suggestions}".format(
                    intent=row.get("intent_type"),
                    domains=row.get("implied_domains"),
                    suggestions=row.get("suggested_title_terms"),
                )
            )
            if strategy.get("reason"):
                lines.append(f"router_reason={strategy.get('reason')}")
            for index, match in enumerate(row.get("matches", []), start=1):
                lines.append(
                    f"{index}. {match.get('name')} | score={match.get('score')} | routes={match.get('route_evidence')}"
                )
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    results_by_mode = {}
    for mode_name, config in MODES.items():
        print(f"Running mode: {mode_name}", flush=True)
        results_by_mode[mode_name] = run_mode(mode_name, config)

    report = format_report(results_by_mode)
    output_path = OUTPUT_DIR / f"strategy_router_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    output_path.write_text(report, encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
