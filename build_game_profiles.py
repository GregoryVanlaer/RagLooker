from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import ollama

from recommender import BASE_DIR, DB_PATH, OLLAMA_MODEL
from steam_sqlite import load_games_from_sqlite, load_reviews_for_profile_from_sqlite


OUTPUT_DIR = BASE_DIR / ".cache"
PROFILE_LIMIT_ENV = os.environ.get("RAGLOOKER_GAME_PROFILE_MAX_GAMES", "50").strip().lower()
PROFILE_LIMIT = None if PROFILE_LIMIT_ENV in {"", "all", "none", "0"} else int(PROFILE_LIMIT_ENV)
REVIEWS_PER_GAME = int(os.environ.get("RAGLOOKER_GAME_PROFILE_REVIEWS_PER_GAME", "12"))
TEMPERATURE = float(os.environ.get("RAGLOOKER_OLLAMA_TEMPERATURE", "0.2"))
TIMEOUT_SECONDS = float(os.environ.get("RAGLOOKER_OLLAMA_TIMEOUT_SECONDS", "240"))
MIN_RECOMMENDATIONS = int(os.environ.get("RAGLOOKER_GAME_PROFILE_MIN_RECOMMENDATIONS", "0"))


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = profile_output_path()
    profiles = load_existing_profiles(output_path)
    games = select_games_for_profiles(PROFILE_LIMIT)
    total = len(games)

    print(f"Writing game profiles to {output_path}")
    print(f"Selected {total} games")
    print(f"Model: {OLLAMA_MODEL}")
    print(f"Reviews per game: {REVIEWS_PER_GAME}")

    for index, (app_id, raw) in enumerate(games, start=1):
        if app_id in profiles:
            continue

        started = time.perf_counter()
        reviews = load_reviews_for_profile_from_sqlite(DB_PATH, app_id, REVIEWS_PER_GAME)
        try:
            profile = build_profile(app_id, raw, reviews)
            profile["status"] = "ok"
        except Exception as exc:
            profile = empty_profile(app_id, raw.get("name", "Unknown title"), f"error: {type(exc).__name__}")
            profile["error"] = str(exc)

        profiles[app_id] = profile
        save_profiles(output_path, profiles)
        elapsed = time.perf_counter() - started
        print(f"[{index}/{total}] {raw.get('name', 'Unknown title')}: {profile['status']} in {elapsed:.1f}s")

    print(f"Done. Profiles saved to {output_path}")


def select_games_for_profiles(limit: int | None) -> list[tuple[str, dict[str, Any]]]:
    games = load_games_from_sqlite(DB_PATH, None)
    if MIN_RECOMMENDATIONS > 0:
        games = [
            (app_id, raw)
            for app_id, raw in games
            if int(raw.get("recommendations") or 0) >= MIN_RECOMMENDATIONS
        ]
    games.sort(
        key=lambda item: (
            int(item[1].get("recommendations") or 0),
            int(item[1].get("positive") or 0) + int(item[1].get("negative") or 0),
        ),
        reverse=True,
    )
    return games if limit is None else games[:limit]


def profile_output_path() -> Path:
    model_label = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
    limit_label = PROFILE_LIMIT if PROFILE_LIMIT is not None else "all"
    return OUTPUT_DIR / (
        f"game_profiles_model-{model_label}"
        f"_games-{limit_label}"
        f"_reviews-{REVIEWS_PER_GAME}.jsonl"
    )


def load_existing_profiles(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    profiles: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            profile = json.loads(line)
        except json.JSONDecodeError:
            continue
        app_id = str(profile.get("app_id") or "")
        if app_id:
            profiles[app_id] = profile
    return profiles


def save_profiles(path: Path, profiles: dict[str, dict[str, Any]]) -> None:
    ordered_profiles = sorted(
        profiles.values(),
        key=lambda profile: int(profile.get("recommendations") or 0),
        reverse=True,
    )
    text = "\n".join(json.dumps(profile, ensure_ascii=False) for profile in ordered_profiles)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def build_profile(
    app_id: str,
    raw: dict[str, Any],
    reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    prompt = build_profile_prompt(raw, reviews)
    payload = call_profile_llm(prompt)
    profile = {
        "app_id": app_id,
        "name": raw.get("name", "Unknown title"),
        "recommendations": int(raw.get("recommendations") or 0),
        "positive": int(raw.get("positive") or 0),
        "negative": int(raw.get("negative") or 0),
        "reviews_used": len(reviews),
        "core_experience": str(payload.get("core_experience") or ""),
        "difficulty": enum_value(payload.get("difficulty"), {"low", "medium", "high", "unknown"}),
        "reflex_demand": enum_value(payload.get("reflex_demand"), {"low", "medium", "high", "unknown"}),
        "strategic_depth": enum_value(payload.get("strategic_depth"), {"low", "medium", "high", "unknown"}),
        "complexity": enum_value(payload.get("complexity"), {"low", "medium", "high", "unknown"}),
        "narrative_focus": enum_value(payload.get("narrative_focus"), {"low", "medium", "high", "unknown"}),
        "social_style": string_list(payload.get("social_style"), limit=4),
        "mood": string_list(payload.get("mood"), limit=6),
        "session_style": string_list(payload.get("session_style"), limit=4),
        "good_for": string_list(payload.get("good_for"), limit=6),
        "not_good_for": string_list(payload.get("not_good_for"), limit=6),
        "what_players_liked": string_list(payload.get("what_players_liked"), limit=8),
        "what_players_disliked": string_list(payload.get("what_players_disliked"), limit=8),
    }
    profile["profile_text"] = build_profile_text(profile)
    return profile


def build_profile_prompt(raw: dict[str, Any], reviews: list[dict[str, Any]]) -> str:
    tags = list((raw.get("tags") or {}).keys())[:12] if isinstance(raw.get("tags"), dict) else raw.get("tags", [])[:12]
    metadata = {
        "name": raw.get("name"),
        "short_description": raw.get("short_description"),
        "genres": raw.get("genres", [])[:8],
        "categories": raw.get("categories", [])[:10],
        "tags": tags,
        "positive": raw.get("positive"),
        "negative": raw.get("negative"),
        "recommendations": raw.get("recommendations"),
    }
    review_lines = [
        {
            "sentiment": "positive" if review.get("voted_up") else "negative",
            "votes_up": review.get("votes_up", 0),
            "text": review.get("review", "")[:800],
        }
        for review in reviews
    ]
    return (
        "Create a reusable structured game profile for retrieval. Use metadata and review evidence only. "
        "Do not recommend the game. If evidence is weak, use unknown or broad wording. "
        "Separate what players liked from what players disliked.\n\n"
        "Return strict JSON with this schema:\n"
        "{"
        '"core_experience": "one sentence", '
        '"difficulty": "low|medium|high|unknown", '
        '"reflex_demand": "low|medium|high|unknown", '
        '"strategic_depth": "low|medium|high|unknown", '
        '"complexity": "low|medium|high|unknown", '
        '"narrative_focus": "low|medium|high|unknown", '
        '"social_style": ["solo/cooperative/competitive/multiplayer/party"], '
        '"mood": ["relaxing/tense/mysterious/funny/cozy/dark/etc"], '
        '"session_style": ["short sessions/long sessions/replayable/etc"], '
        '"good_for": ["audiences or use cases"], '
        '"not_good_for": ["audiences or use cases"], '
        '"what_players_liked": ["review-supported likes"], '
        '"what_players_disliked": ["review-supported dislikes"]'
        "}\n\n"
        f"Metadata:\n{json.dumps(metadata, ensure_ascii=False)}\n\n"
        f"Sample reviews:\n{json.dumps(review_lines, ensure_ascii=False)}"
    )


def call_profile_llm(prompt: str) -> dict[str, Any]:
    client = ollama.Client(timeout=TIMEOUT_SECONDS)
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You create grounded structured profiles for Steam games. "
                    "Return strict JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        think=False,
        format="json",
        options={
            "temperature": TEMPERATURE,
            "top_p": 0.9,
            "num_predict": 700,
        },
    )
    content = response.message.content.strip()
    if not content:
        raise ValueError("empty Ollama response")
    return json.loads(content)


def build_profile_text(profile: dict[str, Any]) -> str:
    parts = [
        f"core experience: {profile['core_experience']}",
        f"difficulty: {profile['difficulty']}",
        f"reflex demand: {profile['reflex_demand']}",
        f"strategic depth: {profile['strategic_depth']}",
        f"complexity: {profile['complexity']}",
        f"narrative focus: {profile['narrative_focus']}",
        "social style: " + ", ".join(profile["social_style"]),
        "mood: " + ", ".join(profile["mood"]),
        "session style: " + ", ".join(profile["session_style"]),
        "good for: " + ", ".join(profile["good_for"]),
        "not good for: " + ", ".join(profile["not_good_for"]),
        "players liked: " + ", ".join(profile["what_players_liked"]),
        "players disliked: " + ", ".join(profile["what_players_disliked"]),
    ]
    return ". ".join(part for part in parts if part.strip())


def enum_value(value: Any, allowed: set[str]) -> str:
    normalized = str(value or "unknown").lower().strip()
    return normalized if normalized in allowed else "unknown"


def string_list(value: Any, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned = []
    seen = set()
    for item in value:
        text = str(item).lower().strip()
        if not text or text in seen:
            continue
        cleaned.append(text)
        seen.add(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def empty_profile(app_id: str, name: str, status: str) -> dict[str, Any]:
    return {
        "app_id": app_id,
        "name": name,
        "status": status,
        "recommendations": 0,
        "positive": 0,
        "negative": 0,
        "reviews_used": 0,
        "core_experience": "",
        "difficulty": "unknown",
        "reflex_demand": "unknown",
        "strategic_depth": "unknown",
        "complexity": "unknown",
        "narrative_focus": "unknown",
        "social_style": [],
        "mood": [],
        "session_style": [],
        "good_for": [],
        "not_good_for": [],
        "what_players_liked": [],
        "what_players_disliked": [],
        "profile_text": "",
    }


if __name__ == "__main__":
    main()
