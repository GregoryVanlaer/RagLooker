from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from recommender import create_search_engine


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / ".cache"
EVAL_MODE_LABEL = os.environ.get("RAGLOOKER_EVAL_MODE_LABEL", "current").strip() or "current"


EVAL_CASES = [
    {
        "category": "broad_popular_sports",
        "query": "I want the best sports game people actually play",
        "human_interpretation": "A mainstream, widely played sports game; should not be dominated by tiny literal sports matches.",
        "human_expected_without_system_output": [
            "EA SPORTS FC / FIFA",
            "NBA 2K",
            "Football Manager",
            "eFootball",
            "Rocket League",
            "F1",
        ],
        "expected_terms": ["ea sports fc", "fifa", "nba 2k", "football manager", "efootball", "rocket league", "f1"],
    },
    {
        "category": "similar_to_exclusion",
        "query": "something like Call of Duty but not Call of Duty",
        "human_interpretation": "Mainstream military/FPS gameplay while excluding Call of Duty titles.",
        "human_expected_without_system_output": [
            "Battlefield",
            "Insurgency",
            "Arma",
            "Hell Let Loose",
            "Counter-Strike",
            "Squad",
        ],
        "expected_terms": ["battlefield", "insurgency", "arma", "hell let loose", "counter-strike", "squad"],
    },
    {
        "category": "specific_sport",
        "query": "a popular basketball game",
        "human_interpretation": "A popular playable basketball game, with NBA 2K as the most likely family.",
        "human_expected_without_system_output": [
            "NBA 2K",
            "Freestyle 2",
            "Blacktop Hoops",
        ],
        "expected_terms": ["nba 2k", "freestyle 2", "blacktop hoops"],
    },
    {
        "category": "specific_sport",
        "query": "a football game most people would know",
        "human_interpretation": "Global football/soccer, because the query does not mention NFL, Madden, or American football.",
        "human_expected_without_system_output": [
            "EA SPORTS FC / FIFA",
            "eFootball",
            "Football Manager",
        ],
        "expected_terms": ["ea sports fc", "fifa", "efootball", "football manager"],
    },
    {
        "category": "mood",
        "query": "a relaxing game I can play after work",
        "human_interpretation": "A low-stress cozy or relaxing game, ideally a known comfort-game family.",
        "human_expected_without_system_output": [
            "Stardew Valley",
            "Unpacking",
            "Dorfromantik",
            "A Short Hike",
            "PowerWash Simulator",
        ],
        "expected_terms": ["stardew valley", "unpacking", "dorfromantik", "a short hike", "powerwash simulator"],
    },
    {
        "category": "popular_horror",
        "query": "a scary game that is actually famous",
        "human_interpretation": "A well-known horror game, not just any niche game tagged scary.",
        "human_expected_without_system_output": [
            "Resident Evil",
            "Outlast",
            "Dead by Daylight",
            "Phasmophobia",
            "Amnesia",
        ],
        "expected_terms": ["resident evil", "outlast", "dead by daylight", "phasmophobia", "amnesia"],
    },
    {
        "category": "latent_athlete_reference",
        "query": "I want to feel like Kobe Bryant",
        "human_interpretation": "A basketball game that supports the fantasy of playing like an NBA star.",
        "human_expected_without_system_output": [
            "NBA 2K",
            "Blacktop Hoops",
            "basketball career/simulation games",
        ],
        "expected_terms": ["nba 2k", "blacktop hoops", "basketball"],
    },
    {
        "category": "latent_object_reference",
        "query": "I want to use my batmobile",
        "human_interpretation": "A Batman/superhero game with vehicle or action fantasy, especially Arkham-style games.",
        "human_expected_without_system_output": [
            "Batman Arkham",
            "LEGO Batman",
            "Mad Max",
        ],
        "expected_terms": ["batman", "arkham", "lego batman", "mad max"],
    },
    {
        "category": "licensed_or_cinematic",
        "query": "movie related games",
        "human_interpretation": "Either licensed movie tie-in games or interactive/cinematic games.",
        "human_expected_without_system_output": [
            "Late Shift",
            "The Complex",
            "She Sees Red",
            "LEGO Star Wars",
            "LEGO Jurassic World",
            "Uncharted",
        ],
        "expected_terms": ["late shift", "the complex", "she sees red", "star wars", "jurassic", "uncharted"],
    },
    {
        "category": "latent_character_reference",
        "query": "I want a game like John Wick",
        "human_interpretation": "Stylish gun action, precise combat, cinematic action-hero fantasy.",
        "human_expected_without_system_output": [
            "Max Payne",
            "SUPERHOT",
            "Midnight Fight Express",
            "tactical/stylish shooter games",
        ],
        "expected_terms": ["max payne", "superhot", "midnight fight express", "shooter"],
    },
    {
        "category": "latent_franchise_reference",
        "query": "I want something like Harry Potter",
        "human_interpretation": "Wizard fantasy, magic school, spellcasting, or licensed Harry Potter games.",
        "human_expected_without_system_output": [
            "Hogwarts Legacy",
            "LEGO Harry Potter",
            "wizard/magic fantasy games",
        ],
        "expected_terms": ["hogwarts", "lego harry potter", "harry potter", "magic"],
    },
]


def title_hits(titles: list[str], expected_terms: list[str]) -> list[str]:
    hits = []
    normalized_titles = [title.lower() for title in titles]
    for term in expected_terms:
        if any(term in title for title in normalized_titles):
            hits.append(term)
    return hits


def build_failure_notes(row: dict[str, Any]) -> str:
    notes = []
    if row["hit_count"] == 0:
        notes.append("No expected title/family appeared in top results.")
    elif row["hit_count"] < min(2, row["expected_count"]):
        notes.append("Only weak overlap with expected title families.")

    if "fallback" in str(row["ranking_mode"]).lower():
        notes.append(f"Reranker fallback occurred: {row['ranking_mode']}.")

    route_counts = row.get("candidate_route_counts", {})
    if route_counts and route_counts.get("llm_title_suggestion", 0) == 0:
        notes.append("No LLM title-suggestion candidates entered the pool.")

    titles_lower = [title.lower() for title in row["system_titles"]]
    duplicate_family_count = duplicate_family_hits(titles_lower)
    if duplicate_family_count >= 2:
        notes.append("Top results include repeated franchise/family variants.")

    return " ".join(notes) if notes else "No major issue observed."


def duplicate_family_hits(titles_lower: list[str]) -> int:
    families = {
        "nba 2k": "nba 2k",
        "madden": "madden",
        "ea sports fc": "ea sports fc",
        "lego": "lego",
        "batman": "batman",
        "resident evil": "resident evil",
        "outlast": "outlast",
    }
    counts: dict[str, int] = {}
    for title in titles_lower:
        for marker, family in families.items():
            if marker in title:
                counts[family] = counts.get(family, 0) + 1
    return sum(1 for count in counts.values() if count >= 2)


def compact_routes(routes_by_title: dict[str, list[str]]) -> str:
    return " | ".join(f"{title}: {','.join(routes)}" for title, routes in routes_by_title.items())


def make_row(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    titles = [match["name"] for match in result["matches"]]
    routes_by_title = {
        match["name"]: match.get("candidate_routes", [])
        for match in result["matches"]
    }
    hits = title_hits(titles, case["expected_terms"])
    meta = result.get("meta", {})
    plan = meta.get("query_plan", {})
    timing = meta.get("timing_seconds", {})

    row = {
        "mode": EVAL_MODE_LABEL,
        "category": case["category"],
        "query": case["query"],
        "human_interpretation": case["human_interpretation"],
        "human_expected_without_system_output": case["human_expected_without_system_output"],
        "expected_terms": case["expected_terms"],
        "expected_count": len(case["expected_terms"]),
        "system_titles": titles,
        "routes_by_title": routes_by_title,
        "hits": hits,
        "hit_count": len(hits),
        "hit_rate": round(len(hits) / max(len(case["expected_terms"]), 1), 3),
        "top1_hit": bool(hits and any(hit in titles[0].lower() for hit in hits)) if titles else False,
        "query_plan": plan,
        "intent_type": plan.get("intent_type"),
        "specificity": plan.get("specificity"),
        "referenced_entities": plan.get("referenced_entities", []),
        "implied_domains": plan.get("implied_domains", []),
        "suggested_title_terms": plan.get("suggested_title_terms", []),
        "candidate_route_counts": meta.get("candidate_route_counts", {}),
        "ranking_mode": meta.get("ranking_mode"),
        "query_planning_mode": meta.get("query_planning_mode"),
        "generation_mode": meta.get("generation_mode"),
        "total_seconds": timing.get("total_search"),
        "planning_seconds": timing.get("llm_query_planning"),
        "rerank_seconds": timing.get("llm_rerank"),
    }
    row["failure_notes"] = build_failure_notes(row)
    return row


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "mode",
        "category",
        "query",
        "human_interpretation",
        "human_expected_without_system_output",
        "system_titles",
        "hits",
        "hit_count",
        "hit_rate",
        "top1_hit",
        "intent_type",
        "specificity",
        "referenced_entities",
        "implied_domains",
        "suggested_title_terms",
        "candidate_route_counts",
        "routes_by_title",
        "ranking_mode",
        "query_planning_mode",
        "generation_mode",
        "total_seconds",
        "planning_seconds",
        "rerank_seconds",
        "failure_notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output_row = {
                fieldname: row.get(fieldname)
                for fieldname in fieldnames
            }
            output_row.update(
                {
                    "human_expected_without_system_output": " | ".join(row["human_expected_without_system_output"]),
                    "system_titles": " | ".join(row["system_titles"]),
                    "hits": " | ".join(row["hits"]),
                    "referenced_entities": " | ".join(row["referenced_entities"]),
                    "implied_domains": " | ".join(row["implied_domains"]),
                    "suggested_title_terms": " | ".join(row["suggested_title_terms"]),
                    "candidate_route_counts": json.dumps(row["candidate_route_counts"], ensure_ascii=False),
                    "routes_by_title": compact_routes(row["routes_by_title"]),
                }
            )
            writer.writerow(
                output_row
            )


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    avg_hit_rate = sum(row["hit_rate"] for row in rows) / max(len(rows), 1)
    avg_total = average_number(row["total_seconds"] for row in rows)
    lines = [
        f"# Blind Intent Evaluation - {EVAL_MODE_LABEL}",
        "",
        f"- Cases: {len(rows)}",
        f"- Average hit rate: {avg_hit_rate:.3f}",
        f"- Average total seconds: {avg_total:.3f}" if avg_total is not None else "- Average total seconds: unavailable",
        "",
        "| Category | Query | Expected interpretation | Top results | Hits | Timing | Notes |",
        "| --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for row in rows:
        timing = f"{row['total_seconds']:.2f}s" if isinstance(row["total_seconds"], (int, float)) else "n/a"
        lines.append(
            "| "
            + " | ".join(
                [
                    md_escape(row["category"]),
                    md_escape(row["query"]),
                    md_escape(row["human_interpretation"]),
                    md_escape("; ".join(row["system_titles"])),
                    md_escape(f"{row['hit_count']} ({', '.join(row['hits']) or 'none'})"),
                    timing,
                    md_escape(row["failure_notes"]),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def average_number(values: Any) -> float | None:
    numbers = [value for value in values if isinstance(value, (int, float))]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def md_escape(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    engine = create_search_engine()
    rows = []

    for case in EVAL_CASES:
        result = engine.search(case["query"])
        row = make_row(case, result)
        rows.append(row)
        print_case(row)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"blind_intent_eval_{EVAL_MODE_LABEL}_{timestamp}"
    json_path = OUTPUT_DIR / f"{base_name}.json"
    csv_path = OUTPUT_DIR / f"{base_name}.csv"
    markdown_path = OUTPUT_DIR / f"{base_name}.md"
    write_json(json_path, rows)
    write_csv(csv_path, rows)
    write_markdown(markdown_path, rows)

    print("\nSaved:")
    print(f"- {json_path}")
    print(f"- {csv_path}")
    print(f"- {markdown_path}")


def print_case(row: dict[str, Any]) -> None:
    print(f"\nQUERY: {row['query']}")
    print(f"Category: {row['category']}")
    print(f"Human interpretation: {row['human_interpretation']}")
    print("Human expected:", "; ".join(row["human_expected_without_system_output"]))
    print("System:", "; ".join(row["system_titles"]))
    print("Routes:", compact_routes(row["routes_by_title"]))
    print(f"Hits: {row['hit_count']} -> {', '.join(row['hits']) or 'none'}")
    print(f"Timing: total={row['total_seconds']} planning={row['planning_seconds']} rerank={row['rerank_seconds']}")
    print(f"Notes: {row['failure_notes']}")


if __name__ == "__main__":
    main()
