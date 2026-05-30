from __future__ import annotations

import time
from pathlib import Path

from recommender import (
    EMBEDDING_MODEL,
    EMBEDDING_BACKEND,
    EMBEDDING_RETRIEVAL_WEIGHT,
    ENABLE_EMBEDDING_RETRIEVAL,
    ENABLE_LLM_QUERY_PLANNING,
    ENABLE_LLM_RERANK,
    ENABLE_REVIEW_RETRIEVAL,
    ENABLE_REVIEW_STATS,
    LLM_RERANK_CANDIDATE_COUNT,
    MAX_GAMES,
    METADATA_RETRIEVAL_WEIGHT,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
    REVIEW_INDEX_REVIEWS_PER_GAME,
    REVIEW_RETRIEVAL_WEIGHT,
    REVIEWS_PER_GAME,
    create_search_engine,
)


EVALUATION_QUERIES = [
    "cozy farming game with crafting",
    "competitive tactical multiplayer shooter",
    "story rich detective mystery game",
    "turn based fantasy strategy game",
    "relaxing puzzle game for short sessions",
    "free multiplayer shooter for windows",
]


def main() -> None:
    engine = create_search_engine()
    lines = [
        "# Recommender Evaluation",
        "",
        f"Model: `{OLLAMA_MODEL}`",
        f"Temperature: `{OLLAMA_TEMPERATURE}`",
        f"Max games setting: `{MAX_GAMES if MAX_GAMES is not None else 'all'}`",
        f"Review retrieval enabled: `{ENABLE_REVIEW_RETRIEVAL}`",
        f"Review stats enabled: `{ENABLE_REVIEW_STATS}`",
        f"Embedding retrieval enabled: `{ENABLE_EMBEDDING_RETRIEVAL}`",
        f"Embedding model: `{EMBEDDING_MODEL}`",
        f"Embedding backend: `{EMBEDDING_BACKEND}`",
        f"Embedding retrieval weight: `{EMBEDDING_RETRIEVAL_WEIGHT}`",
        f"LLM query planning enabled: `{ENABLE_LLM_QUERY_PLANNING}`",
        f"LLM rerank enabled: `{ENABLE_LLM_RERANK}`",
        f"LLM rerank candidate count: `{LLM_RERANK_CANDIDATE_COUNT}`",
        f"Review index reviews per game: `{REVIEW_INDEX_REVIEWS_PER_GAME}`",
        f"Answer snippets per game: `{REVIEWS_PER_GAME}`",
        f"Metadata retrieval weight: `{METADATA_RETRIEVAL_WEIGHT}`",
        f"Review retrieval weight: `{REVIEW_RETRIEVAL_WEIGHT}`",
        f"Indexed games: `{len(engine.records)}`",
        "",
    ]

    for query in EVALUATION_QUERIES:
        start = time.perf_counter()
        result = engine.search(query)
        elapsed = time.perf_counter() - start

        lines.extend(
            [
                f"## Query: {query}",
                "",
                f"- Response time: `{elapsed:.2f}s`",
                f"- Retrieval mode: `{result['meta'].get('retrieval_mode')}`",
                f"- Generation mode: `{result['meta'].get('generation_mode')}`",
                f"- Ranking mode: `{result['meta'].get('ranking_mode')}`",
                f"- Query planning mode: `{result['meta'].get('query_planning_mode')}`",
                "",
                "### Top Matches",
                "",
            ]
        )

        for index, match in enumerate(result["matches"], start=1):
            tags = ", ".join((match.get("tags") or [])[:5])
            genres = ", ".join((match.get("genres") or [])[:3])
            lines.append(
                f"{index}. `{match['name']}` - score `{match['score']}` - "
                f"genres: {genres or 'unknown'} - tags: {tags or 'unknown'}"
            )

        lines.extend(
            [
                "",
                "### Answer",
                "",
                result["answer"],
                "",
                "### Manual Judgment",
                "",
                "- Fit: `TODO: good / mixed / bad`",
                "- Grounded: `TODO: yes / partly / no`",
                "- Notes: `TODO`",
                "",
            ]
        )

    safe_model_name = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
    output_path = Path(f"evaluation_results_{safe_model_name}.md")
    output_path.write_text("\n".join(lines), encoding="utf-8-sig")
    print(f"Wrote {output_path.resolve()}")


if __name__ == "__main__":
    main()
