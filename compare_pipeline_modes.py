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
    "I want something quite hard to play for a casual gamer",
    "I want a challenging but fair game with a high skill ceiling and rewarding mechanics",
    "the most popular games",
    "a popular basketball game",
    "a football game most people would know",
    "a relaxing game I can play after work",
    "a scary game that is actually famous",
    "something like Call of Duty but not Call of Duty",
    "I want to use my batmobile",
    "I want a game like John Wick",
]


MODES = {
    "fast_bm25": {
        "RAGLOOKER_MAX_GAMES": "all",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "0",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_LLM_QUERY_PLANNING": "0",
        "RAGLOOKER_ENABLE_LLM_RERANK": "0",
        "RAGLOOKER_ENABLE_LLM_ANSWER": "0",
        "RAGLOOKER_ENABLE_TIMING_DIAGNOSTICS": "1",
    },
    "quality_llm_bm25": {
        "RAGLOOKER_MAX_GAMES": "all",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "0",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_LLM_QUERY_PLANNING": "1",
        "RAGLOOKER_ENABLE_LLM_RERANK": "1",
        "RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT": "12",
        "RAGLOOKER_ENABLE_LLM_ANSWER": "0",
        "RAGLOOKER_ENABLE_TIMING_DIAGNOSTICS": "1",
        "RAGLOOKER_OLLAMA_TEMPERATURE": "0.2",
        "RAGLOOKER_OLLAMA_TIMEOUT_SECONDS": "180",
    },
    "hybrid_embeddings": {
        "RAGLOOKER_MAX_GAMES": "all",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "0",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "1",
        "RAGLOOKER_EMBEDDING_MODEL": "nomic-embed-text",
        "RAGLOOKER_EMBEDDING_BACKEND": "faiss",
        "RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT": "0.35",
        "RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE": "120",
        "RAGLOOKER_ENABLE_LLM_QUERY_PLANNING": "0",
        "RAGLOOKER_ENABLE_LLM_RERANK": "1",
        "RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT": "12",
        "RAGLOOKER_ENABLE_LLM_ANSWER": "0",
        "RAGLOOKER_ENABLE_TIMING_DIAGNOSTICS": "1",
        "RAGLOOKER_OLLAMA_TEMPERATURE": "0.2",
        "RAGLOOKER_OLLAMA_TIMEOUT_SECONDS": "180",
    },
    "hybrid_full_llm": {
        "RAGLOOKER_MAX_GAMES": "all",
        "RAGLOOKER_ENABLE_REVIEW_RETRIEVAL": "0",
        "RAGLOOKER_ENABLE_REVIEW_STATS": "0",
        "RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL": "1",
        "RAGLOOKER_EMBEDDING_MODEL": "nomic-embed-text",
        "RAGLOOKER_EMBEDDING_BACKEND": "faiss",
        "RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT": "0.35",
        "RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE": "120",
        "RAGLOOKER_ENABLE_LLM_QUERY_PLANNING": "1",
        "RAGLOOKER_ENABLE_LLM_RERANK": "1",
        "RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT": "12",
        "RAGLOOKER_ENABLE_LLM_ANSWER": "0",
        "RAGLOOKER_ENABLE_TIMING_DIAGNOSTICS": "1",
        "RAGLOOKER_OLLAMA_TEMPERATURE": "0.2",
        "RAGLOOKER_OLLAMA_TIMEOUT_SECONDS": "180",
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
    rows.append({
        "prompt": prompt,
        "ranking_mode": meta.get("ranking_mode"),
        "query_planning_mode": meta.get("query_planning_mode"),
        "generation_mode": meta.get("generation_mode"),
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
    env.setdefault("RAGLOOKER_OLLAMA_MODEL", "llama3.1:8b")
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
                "error": completed.stderr.strip() or completed.stdout.strip(),
                "mode": mode_name,
            }
        ]
    output = completed.stdout.strip().splitlines()[-1]
    return json.loads(output)


def format_report(results_by_mode: dict[str, list[dict]]) -> str:
    lines = [
        "RAGLooker Pipeline Mode Comparison",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Evaluation note: LLM answer generation is disabled here so the comparison focuses on retrieval and reranking.",
        "",
        "Modes:",
        "- fast_bm25: BM25/deterministic, no embeddings, no LLM planner/reranker",
        "- quality_llm_bm25: LLM planner + BM25 + LLM reranker",
        "- hybrid_embeddings: deterministic planning + BM25 + FAISS embeddings + LLM reranker",
        "- hybrid_full_llm: LLM planner + BM25 + FAISS embeddings + LLM reranker",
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

            timing = row.get("timing_seconds") or {}
            lines.append(
                "planning={planning} | ranking={ranking} | total={total}s".format(
                    planning=row.get("query_planning_mode"),
                    ranking=row.get("ranking_mode"),
                    total=timing.get("total_search"),
                )
            )
            lines.append(
                "intent={intent} | domains={domains} | suggestions={suggestions}".format(
                    intent=row.get("intent_type"),
                    domains=row.get("implied_domains"),
                    suggestions=row.get("suggested_title_terms"),
                )
            )
            lines.append(f"route_counts={row.get('candidate_route_counts')}")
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
    output_path = OUTPUT_DIR / f"pipeline_mode_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    output_path.write_text(report, encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
