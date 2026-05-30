from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import ollama

from recommender import BASE_DIR, DB_PATH, MAX_GAMES, OLLAMA_MODEL
from steam_sqlite import load_games_from_sqlite, load_reviews_for_profile_from_sqlite


OUTPUT_DIR = BASE_DIR / ".cache"
REVIEWS_PER_GAME = int(os.environ.get("RAGLOOKER_REVIEW_PROFILE_REVIEWS_PER_GAME", "30"))
BATCH_SIZE = int(os.environ.get("RAGLOOKER_REVIEW_PROFILE_BATCH_SIZE", "10"))
MAX_PROFILE_GAMES_ENV = os.environ.get("RAGLOOKER_REVIEW_PROFILE_MAX_GAMES", "100").strip().lower()
MAX_PROFILE_GAMES = None if MAX_PROFILE_GAMES_ENV in {"", "all", "none", "0"} else int(MAX_PROFILE_GAMES_ENV)
TEMPERATURE = float(os.environ.get("RAGLOOKER_OLLAMA_TEMPERATURE", "0.2"))
TIMEOUT_SECONDS = float(os.environ.get("RAGLOOKER_OLLAMA_TIMEOUT_SECONDS", "240"))


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = profile_output_path()
    profiles = load_existing_profiles(output_path)

    game_limit = MAX_PROFILE_GAMES if MAX_PROFILE_GAMES is not None else MAX_GAMES
    games = load_games_from_sqlite(DB_PATH, game_limit)
    total = len(games)

    print(f"Writing profiles to {output_path}")
    print(f"Loaded {total} games for profile generation")
    print(f"Using model {OLLAMA_MODEL}, {REVIEWS_PER_GAME} reviews/game, batch size {BATCH_SIZE}")

    for index, (app_id, raw) in enumerate(games, start=1):
        if app_id in profiles:
            continue

        name = raw.get("name", "Unknown title")
        start = time.perf_counter()
        reviews = load_reviews_for_profile_from_sqlite(DB_PATH, app_id, REVIEWS_PER_GAME)
        if not reviews:
            profiles[app_id] = empty_profile(app_id, name, "no_reviews")
            save_profiles(output_path, profiles)
            print(f"[{index}/{total}] {name}: no reviews")
            continue

        try:
            profile = build_profile_for_game(app_id, name, reviews)
            profile["status"] = "ok"
        except Exception as exc:
            profile = empty_profile(app_id, name, f"error: {type(exc).__name__}")
            profile["error"] = str(exc)

        profiles[app_id] = profile
        save_profiles(output_path, profiles)
        elapsed = time.perf_counter() - start
        print(f"[{index}/{total}] {name}: {profile['status']} in {elapsed:.1f}s")

    print(f"Done. Profiles saved to {output_path}")


def profile_output_path() -> Path:
    max_games_label = MAX_PROFILE_GAMES if MAX_PROFILE_GAMES is not None else "all"
    model_label = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
    return OUTPUT_DIR / (
        f"review_profiles_model-{model_label}"
        f"_games-{max_games_label}"
        f"_reviews-{REVIEWS_PER_GAME}.json"
    )


def load_existing_profiles(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    profiles = payload.get("profiles", {})
    if not isinstance(profiles, dict):
        return {}
    return profiles


def save_profiles(path: Path, profiles: dict[str, dict[str, Any]]) -> None:
    payload = {
        "model": OLLAMA_MODEL,
        "reviews_per_game": REVIEWS_PER_GAME,
        "batch_size": BATCH_SIZE,
        "profiles": profiles,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_profile_for_game(
    app_id: str,
    name: str,
    reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    batch_profiles = []
    for batch_index, batch in enumerate(chunked(reviews, BATCH_SIZE), start=1):
        batch_profiles.append(extract_batch_profile(name, batch, batch_index))
    final_profile = merge_batch_profiles(name, batch_profiles)
    final_profile["app_id"] = app_id
    final_profile["name"] = name
    final_profile["reviews_used"] = len(reviews)
    return final_profile


def extract_batch_profile(
    name: str,
    reviews: list[dict[str, Any]],
    batch_index: int,
) -> dict[str, Any]:
    review_text = "\n".join(
        f"{idx}. sentiment={'positive' if review['voted_up'] else 'negative'}; text={review['review']}"
        for idx, review in enumerate(reviews, start=1)
    )
    prompt = (
        f"Game: {name}\n"
        f"Review batch: {batch_index}\n\n"
        "Extract themes supported only by these Steam reviews.\n"
        "Return strict JSON with this schema:\n"
        '{"about": ["what players say the game is about"], '
        '"liked": ["things players liked"], '
        '"disliked": ["things players disliked"]}\n\n'
        f"Reviews:\n{review_text}"
    )
    return call_json(prompt, num_predict=450)


def merge_batch_profiles(name: str, batch_profiles: list[dict[str, Any]]) -> dict[str, Any]:
    prompt = (
        f"Game: {name}\n\n"
        "Condense these extracted review themes into one compact player-feedback profile.\n"
        "Return strict JSON with this schema:\n"
        '{"about": "1-2 sentence summary of what players say the game is about", '
        '"liked": ["3-6 short liked themes"], '
        '"disliked": ["3-6 short disliked themes"], '
        '"rag_text": "compact text suitable for retrieval"}\n\n'
        f"Batch profiles:\n{json.dumps(batch_profiles, ensure_ascii=False)}"
    )
    profile = call_json(prompt, num_predict=550)
    return {
        "about": str(profile.get("about", "")),
        "liked": as_string_list(profile.get("liked")),
        "disliked": as_string_list(profile.get("disliked")),
        "rag_text": str(profile.get("rag_text", "")),
    }


def call_json(prompt: str, num_predict: int) -> dict[str, Any]:
    client = ollama.Client(timeout=TIMEOUT_SECONDS)
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You summarize Steam reviews into grounded structured data. "
                    "Use only the provided reviews. Return strict JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        think=False,
        format="json",
        options={
            "temperature": TEMPERATURE,
            "top_p": 0.9,
            "num_predict": num_predict,
        },
    )
    content = response.message.content.strip()
    if not content:
        raise ValueError("empty Ollama response")
    return json.loads(content)


def as_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def empty_profile(app_id: str, name: str, status: str) -> dict[str, Any]:
    return {
        "app_id": app_id,
        "name": name,
        "status": status,
        "reviews_used": 0,
        "about": "",
        "liked": [],
        "disliked": [],
        "rag_text": "",
    }


def chunked(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


if __name__ == "__main__":
    main()
