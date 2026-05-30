from __future__ import annotations

import time
import re
from pathlib import Path

import recommender
from recommender import create_search_engine


TEMPERATURES = [0.1, 0.3, 0.8]

GROUNDING_TEST_QUERIES = [
    "cozy farming game with crafting and cute animals",
    "competitive tactical multiplayer shooter like Counter-Strike",
    "story rich detective mystery game with puzzles",
]


def main() -> None:
    engine = create_search_engine()
    known_names = [
        record.name
        for record in engine.records
        if len(record.name) >= 5
    ]

    lines = [
        "# Temperature Grounding Test",
        "",
        f"Model: `{recommender.OLLAMA_MODEL}`",
        f"Indexed games: `{len(engine.records)}`",
        f"LLM rerank enabled: `{recommender.ENABLE_LLM_RERANK}`",
        "",
        "This test checks whether generated answers mention Steam database titles outside the returned candidate list.",
        "It is a heuristic: it catches exact title mentions from the indexed database, but unknown invented names still need manual review.",
        "",
    ]

    for temperature in TEMPERATURES:
        recommender.OLLAMA_TEMPERATURE = temperature
        lines.extend([f"## Temperature {temperature}", ""])

        for query in GROUNDING_TEST_QUERIES:
            start = time.perf_counter()
            result = engine.search(query)
            elapsed = time.perf_counter() - start
            candidate_names = {match["name"] for match in result["matches"]}
            recommended_names = extract_recommended_names(result["answer"])
            outside_mentions = find_outside_candidate_recommendations(
                result["answer"],
                known_names,
                candidate_names,
                recommended_names,
            )

            lines.extend(
                [
                    f"### Query: {query}",
                    "",
                    f"- Response time: `{elapsed:.2f}s`",
                    f"- Generation mode: `{result['meta'].get('generation_mode')}`",
                    f"- Ranking mode: `{result['meta'].get('ranking_mode')}`",
                    f"- Candidate names: `{', '.join(candidate_names)}`",
                    f"- Extracted recommendation names: `{', '.join(recommended_names) if recommended_names else 'none detected'}`",
                    f"- Outside candidate recommendations: `{', '.join(outside_mentions) if outside_mentions else 'none detected'}`",
                    "",
                    "#### Answer",
                    "",
                    result["answer"],
                    "",
                    "#### Manual Grounding Judgment",
                    "",
                    "- Outside candidate recommendations: `TODO: yes / no / unclear`",
                    "- Notes: `TODO`",
                    "",
                ]
            )

    output_path = Path(f"temperature_grounding_{recommender.OLLAMA_MODEL.replace(':', '_')}.md")
    output_path.write_text("\n".join(lines), encoding="utf-8-sig")
    print(f"Wrote {output_path.resolve()}")


def extract_recommended_names(answer: str) -> list[str]:
    names = []
    for match in re.findall(r"\*\*([^*]+)\*\*", answer):
        cleaned = re.sub(r"^\s*\d+\.\s*", "", match).strip()
        cleaned = re.sub(r"^(best overall match|other good options)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.split(" - ", 1)[0].strip()
        if cleaned and cleaned.lower() not in {"other good options", "best overall match"}:
            names.append(cleaned)
    return list(dict.fromkeys(names))


def find_outside_candidate_recommendations(
    answer: str,
    known_names: list[str],
    candidate_names: set[str],
    recommended_names: list[str],
) -> list[str]:
    outside_mentions = []
    known_lookup = {name.lower(): name for name in known_names}
    candidate_lookup = {name.lower() for name in candidate_names}
    for name in recommended_names:
        name_lower = name.lower()
        if any(
            name_lower == candidate.lower()
            or name_lower in candidate.lower()
            or candidate.lower() in name_lower
            for candidate in candidate_names
        ):
            continue
        if name_lower in known_lookup:
            outside_mentions.append(known_lookup[name_lower])
        else:
            outside_mentions.append(f"{name} (not found in indexed database)")
    return sorted(set(outside_mentions))


if __name__ == "__main__":
    main()
