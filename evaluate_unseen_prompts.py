from __future__ import annotations

from datetime import datetime
from pathlib import Path

from recommender import create_search_engine


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / ".cache"


UNSEEN_PROMPTS = [
    "I want a game where I will fail a lot but slowly get better",
    "I want something mentally demanding, not based on fast reflexes",
    "I want a game to zone out after a stressful day",
    "I want a famous game about surviving with friends",
    "I want a game where choices and story matter more than combat",
    "I want a game that feels lonely and mysterious",
    "I want a game I can play with friends that gets chaotic and funny",
    "I want a game where I can build a base and defend it",
    "I want a game that makes me feel like a detective",
    "I want a game with deep systems that I can spend hundreds of hours learning",
]


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    engine = create_search_engine()
    lines = [
        "RAGLooker Unseen Prompt Generalization Check",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Purpose: test prompts that were not used as direct tuning targets.",
        "Important: this file is for diagnosis, not for adding case-specific fixes.",
        "",
    ]

    for prompt in UNSEEN_PROMPTS:
        result = engine.search(prompt)
        meta = result["meta"]
        plan = meta.get("query_plan") or {}
        lines.extend(
            [
                "=" * 100,
                f"PROMPT: {prompt}",
                "",
                f"query_planning_mode: {meta.get('query_planning_mode')}",
                f"ranking_mode: {meta.get('ranking_mode')}",
                f"generation_mode: {meta.get('generation_mode')}",
                f"timing_seconds: {meta.get('timing_seconds')}",
                f"intent_type: {plan.get('intent_type')}",
                f"implied_domains: {plan.get('implied_domains')}",
                f"implied_experiences: {plan.get('implied_experiences')}",
                f"candidate_families: {plan.get('candidate_families')}",
                f"suggested_title_terms: {plan.get('suggested_title_terms')}",
                f"candidate_route_counts: {meta.get('candidate_route_counts')}",
                "",
                "Top results:",
            ]
        )
        for index, match in enumerate(result["matches"], start=1):
            lines.append(
                f"{index}. {match['name']} | score={match['score']} | routes={match.get('route_evidence')}"
            )
        lines.append("")

    output_path = OUTPUT_DIR / f"unseen_prompt_generalization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
