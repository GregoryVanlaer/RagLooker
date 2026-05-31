from __future__ import annotations

import html
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import ollama
from rank_bm25 import BM25Okapi

from steam_sqlite import (
    load_games_from_sqlite,
    load_review_documents_from_sqlite,
    load_review_stats_from_sqlite,
    load_review_snippets_from_sqlite,
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("RAGLOOKER_DB_PATH", BASE_DIR / "steam_games_reviews_25.sqlite"))
REVIEW_CACHE_DIR = BASE_DIR / ".cache"
REVIEW_STATS_CACHE_DIR = REVIEW_CACHE_DIR
OLLAMA_MODEL = os.environ.get("RAGLOOKER_OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_TIMEOUT_SECONDS = float(os.environ.get("RAGLOOKER_OLLAMA_TIMEOUT_SECONDS", "180"))
OLLAMA_TEMPERATURE = float(os.environ.get("RAGLOOKER_OLLAMA_TEMPERATURE", "0.2"))
MAX_GAMES_ENV = os.environ.get("RAGLOOKER_MAX_GAMES", "all").strip().lower()
MAX_GAMES = None if MAX_GAMES_ENV in {"", "all", "none", "0"} else int(MAX_GAMES_ENV)
DEFAULT_MATCH_COUNT = 5
DEFAULT_CANDIDATE_COUNT = 50
RETRIEVAL_POOL_MULTIPLIER = 8
TEXT_ROUTE_POOL_SIZE = DEFAULT_CANDIDATE_COUNT * RETRIEVAL_POOL_MULTIPLIER
STRUCTURED_ROUTE_POOL_SIZE = 40
POPULARITY_ROUTE_POOL_SIZE = 40
LLM_TITLE_SUGGESTION_ROUTE_POOL_SIZE = 30
GLOBAL_POPULARITY_ROUTE_POOL_SIZE = 40
EMBEDDING_ROUTE_POOL_SIZE = int(os.environ.get("RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE", "80"))
NON_TEXT_ROUTE_PROTECTED_SIZE = 12
YEARLY_FRANCHISE_FAMILIES = {
    "nba 2k",
    "madden nfl",
    "ea football",
    "f1",
    "football manager",
}
FRANCHISE_MARKERS = [
    ("nba 2k", "nba 2k"),
    ("madden nfl", "madden nfl"),
    ("madden", "madden nfl"),
    ("ea sports fc", "ea football"),
    ("fifa", "ea football"),
    ("efootball", "efootball"),
    ("football manager", "football manager"),
    ("f1 ", "f1"),
    ("f1®", "f1"),
    ("counter-strike", "counter-strike"),
    ("battlefield", "battlefield"),
    ("call of duty", "call of duty"),
    ("resident evil", "resident evil"),
    ("outlast", "outlast"),
    ("amnesia", "amnesia"),
    ("lego batman", "lego batman"),
    ("batman", "batman"),
    ("lego harry potter", "lego harry potter"),
    ("harry potter", "harry potter"),
    ("lego star wars", "lego star wars"),
    ("star wars", "star wars"),
    ("lego jurassic", "lego jurassic"),
    ("jurassic", "jurassic"),
    ("max payne", "max payne"),
    ("superhot", "superhot"),
    ("late shift", "late shift"),
    ("the complex", "the complex"),
]
SPORT_INTENTS = {
    "general_sports": {
        "triggers": {"sports", "sport"},
        "match_terms": {
            "sports",
            "football (soccer)",
            "basketball",
            "football (american)",
            "racing",
            "f1",
            "fifa",
            "ea sports fc",
            "nba 2k",
            "football manager",
            "efootball",
            "madden",
        },
        "expansion": (
            " sports sport fifa ea sports fc nba 2k football manager efootball "
            "madden f1 racing soccer basketball team sports simulation popular mainstream"
        ),
        "canonical_title_terms": {
            "fifa",
            "ea sports fc",
            "nba 2k",
            "football manager",
            "efootball",
            "madden",
            "f1",
        },
    },
    "basketball": {
        "triggers": {"basketball", "nba"},
        "match_terms": {"basketball", "nba"},
        "expansion": (
            " nba 2k sports basketball simulation team sports controller "
            "realistic licensed league multiplayer pvp e-sports"
        ),
        "canonical_title_terms": {"nba 2k", "nba"},
    },
    "soccer": {
        "triggers": {"football", "soccer", "fifa", "efootball"},
        "match_terms": {"football (soccer)", "soccer", "fifa", "ea sports fc", "efootball"},
        "expansion": (
            " football soccer fifa ea sports fc efootball sports simulation "
            "team sports controller realistic licensed league multiplayer pvp e-sports"
        ),
        "canonical_title_terms": {"fifa", "ea sports fc", "efootball"},
        "negative_terms": {"american football", "nfl", "madden"},
    },
    "american_football": {
        "triggers": {"nfl", "madden"},
        "match_terms": {"football (american)", "american football", "nfl", "madden"},
        "expansion": (
            " american football nfl madden sports simulation team sports "
            "controller realistic licensed league multiplayer"
        ),
        "canonical_title_terms": {"madden", "nfl"},
    },
}
CATEGORY_INTENTS = {
    "military_fps": {
        "triggers": {"fps", "shooter", "military", "gunplay", "warfare"},
        "match_terms": {
            "fps",
            "first-person shooter",
            "shooter",
            "military",
            "tactical",
            "multiplayer",
            "war",
        },
        "expansion": (
            " battlefield insurgency arma squad hell let loose counter-strike "
            "military fps tactical shooter multiplayer gunplay modern warfare"
        ),
        "canonical_title_terms": {
            "battlefield",
            "insurgency",
            "arma",
            "squad",
            "hell let loose",
            "counter-strike",
            "world war 3",
        },
    },
    "relaxing": {
        "triggers": {"relaxing", "relax", "cozy", "chill", "casual"},
        "match_terms": {"relaxing", "cozy", "casual", "life sim", "farming sim", "wholesome"},
        "expansion": " relaxing cozy casual wholesome life sim farming sim peaceful low stress after work",
        "canonical_title_terms": {"stardew valley", "unpacking", "dorfromantik", "a short hike", "powerwash simulator"},
    },
    "difficult": {
        "triggers": {
            "hard",
            "difficult",
            "challenging",
            "punishing",
            "skill",
            "ceiling",
            "soulslike",
            "roguelike",
        },
        "match_terms": {
            "difficult",
            "souls-like",
            "soulslike",
            "roguelike",
            "rogue-like",
            "precision platformer",
            "bullet hell",
            "boss rush",
            "metroidvania",
            "action roguelike",
        },
        "expansion": (
            " difficult challenging punishing but fair high skill ceiling mastery demanding combat "
            "soulslike souls-like roguelike precision platformer boss rush bullet hell metroidvania"
        ),
        "canonical_title_terms": {
            "elden ring",
            "dark souls",
            "sekiro",
            "hollow knight",
            "hades",
            "celeste",
            "cuphead",
            "dead cells",
            "nioh",
        },
    },
    "horror": {
        "triggers": {"scary", "horror", "frightening", "terrifying"},
        "match_terms": {"horror", "survival horror", "psychological horror", "scary"},
        "expansion": " horror scary survival horror psychological horror famous popular mainstream",
        "canonical_title_terms": {"resident evil", "outlast", "dead by daylight", "phasmophobia", "amnesia"},
    },
    "business_management": {
        "triggers": {"restaurant", "cafe", "business", "tycoon", "expand"},
        "match_terms": {"management", "simulation", "tycoon", "economy", "base building"},
        "expansion": (
            " management business simulation tycoon economy restaurant cafe shop run a business "
            "expand upgrade staff customers logistics"
        ),
        "canonical_title_terms": {"plateup", "tastemaker", "cafeteria nipponica", "restaurant empire"},
    },
    "physics_builder": {
        "triggers": {"machine", "machines", "contraption", "contraptions", "build", "building", "test", "sandbox"},
        "match_terms": {"sandbox", "building", "physics", "automation", "crafting"},
        "expansion": (
            " physics sandbox machine building contraptions engineering automation vehicles "
            "build test experiment creative construction"
        ),
        "canonical_title_terms": {"besiege", "scrap mechanic", "terratech", "gadgeteer", "trailmakers"},
    },
    "detective": {
        "triggers": {
            "detective",
            "investigate",
            "investigation",
            "mystery",
            "case",
            "crime",
            "clue",
            "clues",
            "murder",
            "murders",
            "solve",
            "solving",
        },
        "match_terms": {"detective", "mystery", "investigation", "crime", "noir"},
        "expansion": " detective mystery investigation crime noir narrative story rich clue case city",
        "canonical_title_terms": {
            "disco elysium",
            "sherlock holmes",
            "chicken police",
            "lacuna",
            "obra dinn",
            "golden idol",
        },
    },
    "tactical_squad": {
        "triggers": {
            "squad",
            "soldier",
            "soldiers",
            "turn",
            "turns",
            "tactical",
            "tactics",
            "command",
            "commander",
        },
        "match_terms": {
            "turn-based",
            "tactical",
            "strategy",
            "military",
            "squad-based",
            "grid-based",
            "war",
        },
        "expansion": (
            " tactical squad turn based soldiers command grid based tactics strategy "
            "xcom valkyria chronicles jagged alliance gears tactics"
        ),
        "canonical_title_terms": {
            "xcom",
            "valkyria chronicles",
            "jagged alliance",
            "gears tactics",
            "into the breach",
        },
    },
    "winter_survival": {
        "triggers": {"winter", "cold", "scarce", "resources", "resource", "survive", "survival"},
        "match_terms": {
            "survival",
            "crafting",
            "resource management",
            "open world survival craft",
            "base building",
        },
        "expansion": (
            " winter survival cold scarce resources resource management crafting "
            "base building harsh weather shelter hunger"
        ),
        "canonical_title_terms": {
            "the long dark",
            "frostpunk",
            "this war of mine",
            "sons of the forest",
            "subnautica",
        },
    },
    "fishing_progression": {
        "triggers": {"fishing", "fish", "relaxing", "relax", "cozy", "progression", "progress"},
        "match_terms": {"fishing", "relaxing", "cozy", "simulation", "life sim", "casual"},
        "expansion": (
            " relaxing fishing progression cozy fishing sim upgrade collection "
            "peaceful casual life sim"
        ),
        "canonical_title_terms": {
            "dredge",
            "fishing planet",
            "stardew valley",
            "moonglow bay",
            "catch and cook",
        },
    },
    "short_emotional": {
        "triggers": {"emotional", "short", "touching", "heartfelt"},
        "match_terms": {"emotional", "story rich", "narrative", "short", "walking simulator"},
        "expansion": (
            " short emotional narrative story rich accessible easy walking simulator atmospheric "
            "not difficult low stress"
        ),
        "canonical_title_terms": {"a short hike", "florence", "to the moon", "gris", "before your eyes"},
    },
    "mental_strategy": {
        "triggers": {"mental", "mentally", "demanding", "thinking", "tactics", "strategic", "strategy", "reflexes"},
        "match_terms": {"strategy", "turn-based", "tactical", "puzzle", "management", "grand strategy"},
        "expansion": (
            " mentally demanding strategy tactics turn based tactical planning puzzle thoughtful "
            "complex systems low reflex demand not action not fast reflexes"
        ),
        "canonical_title_terms": {
            "into the breach",
            "xcom",
            "civilization",
            "slay the spire",
            "oxygen not included",
            "factorio",
            "neuroshima hex",
        },
    },
}
ENABLE_LLM_QUERY_PLANNING = os.environ.get("RAGLOOKER_ENABLE_LLM_QUERY_PLANNING", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_LLM_CONCEPT_EXPANSION = os.environ.get("RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
LLM_CONCEPT_EXPANSION_MAX_TERMS = int(os.environ.get("RAGLOOKER_LLM_CONCEPT_EXPANSION_MAX_TERMS", "16"))
LLM_RERANK_CANDIDATE_COUNT = int(os.environ.get("RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT", "12"))
ENABLE_LLM_RERANK = os.environ.get("RAGLOOKER_ENABLE_LLM_RERANK", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_LLM_ANSWER = os.environ.get("RAGLOOKER_ENABLE_LLM_ANSWER", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_STRATEGY_ROUTER = os.environ.get("RAGLOOKER_ENABLE_STRATEGY_ROUTER", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
ENABLE_LLM_STRATEGY_ROUTER = os.environ.get("RAGLOOKER_ENABLE_LLM_STRATEGY_ROUTER", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
STRATEGY_ROUTER_LLM_THRESHOLD = float(os.environ.get("RAGLOOKER_STRATEGY_ROUTER_LLM_THRESHOLD", "0.72"))
ENABLE_TIMING_DIAGNOSTICS = os.environ.get("RAGLOOKER_ENABLE_TIMING_DIAGNOSTICS", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
REVIEW_INDEX_REVIEWS_PER_GAME = int(os.environ.get("RAGLOOKER_REVIEW_INDEX_REVIEWS_PER_GAME", "30"))
ENABLE_REVIEW_RETRIEVAL = os.environ.get("RAGLOOKER_ENABLE_REVIEW_RETRIEVAL", "0").strip().lower() not in {
    "0",
    "false",
    "no",
}
METADATA_RETRIEVAL_WEIGHT = float(os.environ.get("RAGLOOKER_METADATA_RETRIEVAL_WEIGHT", "0.7"))
REVIEW_RETRIEVAL_WEIGHT = float(os.environ.get("RAGLOOKER_REVIEW_RETRIEVAL_WEIGHT", "0.3"))
ENABLE_EMBEDDING_RETRIEVAL = os.environ.get("RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
EMBEDDING_MODEL = os.environ.get("RAGLOOKER_EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_BATCH_SIZE = int(os.environ.get("RAGLOOKER_EMBEDDING_BATCH_SIZE", "64"))
EMBEDDING_RETRIEVAL_WEIGHT = float(os.environ.get("RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT", "0.25"))
EMBEDDING_BACKEND = os.environ.get("RAGLOOKER_EMBEDDING_BACKEND", "faiss").strip().lower()
# Embedding-based ("semantic") routing — see deterministic_strategy_plan. Compares
# the query to abstract vs. concrete concept anchors and routes to the abstract
# plan when the contrastive margin sim(abstract) - sim(concrete) clears the
# threshold. Default ON in the final version (paired with the strategy router);
# keyword matching stays the fallback when disabled or embeddings are unavailable.
ENABLE_EMBEDDING_ROUTER = os.environ.get("RAGLOOKER_ENABLE_EMBEDDING_ROUTER", "1").strip().lower() in {
    "1",
    "true",
    "yes",
}
# Margin threshold (not absolute cosine): abstract prompts score ~+0.02..+0.10,
# concrete prompts ~-0.07..-0.10, so 0.0 separates them.
EMBEDDING_ROUTER_THRESHOLD = float(os.environ.get("RAGLOOKER_EMBEDDING_ROUTER_THRESHOLD", "0.0"))
ABSTRACT_ROUTER_ANCHOR = (
    "a mentally demanding and complex experience that rewards strategic thinking, "
    "meaningful choices and narrative depth over fast reflexes; atmospheric mood, "
    "survival and scarce-resource pressure, slow progression, and an immersive "
    "sense of place or emotion"
)
CONCRETE_ROUTER_ANCHOR = (
    "a specific well-known video game, sports title, or franchise identified by "
    "its name, genre, platform, or popularity"
)
EMBEDDING_BUILD_PROGRESS = os.environ.get("RAGLOOKER_EMBEDDING_BUILD_PROGRESS", "0").strip().lower() in {
    "1",
    "true",
    "yes",
}
REVIEWS_PER_GAME = int(os.environ.get("RAGLOOKER_REVIEWS_PER_GAME", "3"))
ENABLE_REVIEW_STATS = os.environ.get("RAGLOOKER_ENABLE_REVIEW_STATS", "1").strip().lower() not in {
    "0",
    "false",
    "no",
}
REVIEW_STATS_RECENT_DAYS = int(os.environ.get("RAGLOOKER_REVIEW_STATS_RECENT_DAYS", "180"))
MAX_REVIEW_SNIPPET_CHARS = 450
ENABLE_GAME_PROFILES = os.environ.get("RAGLOOKER_ENABLE_GAME_PROFILES", "0").strip().lower() in {
    "1",
    "true",
    "yes",
}
GAME_PROFILE_PATH_ENV = os.environ.get("RAGLOOKER_GAME_PROFILE_PATH", "").strip()


def create_search_engine() -> "GameSearchEngine":
    return GameSearchEngine(DB_PATH)


@dataclass
class GameRecord:
    app_id: str
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return self.raw.get("name", "Unknown title")

    @property
    def short_description(self) -> str:
        return self.raw.get("short_description", "")

    @property
    def searchable_text(self) -> str:
        """
        Metadata document used by retrieval.

        We repeat high-signal fields such as title, genres, and tags because
        keyword retrievers benefit when important terms appear more often.
        """
        genres = self._stringify_list(self.raw.get("genres"))
        categories = self._stringify_list(self.raw.get("categories"))
        developers = self._stringify_list(self.raw.get("developers"))
        publishers = self._stringify_list(self.raw.get("publishers"))
        tags = self._stringify_tags(self.raw.get("tags"))

        fields = [
            self.name,
            self.name,
            self.name,
            self.short_description,
            self.raw.get("about_the_game", ""),
            self.raw.get("detailed_description", ""),
            genres,
            genres,
            categories,
            tags,
            tags,
            developers,
            publishers,
            self.profile_text,
        ]

        return self._clean_text(" ".join(str(field) for field in fields if field))

    @property
    def game_profile(self) -> dict[str, Any]:
        profile = self.raw.get("game_profile")
        return profile if isinstance(profile, dict) else {}

    @property
    def profile_text(self) -> str:
        return str(self.game_profile.get("profile_text") or "")

    def to_result(self, score: float) -> dict[str, Any]:
        profile = self.game_profile
        return {
            "app_id": self.app_id,
            "name": self.name,
            "score": round(score, 4),
            "short_description": self.short_description,
            "genres": self.raw.get("genres", []),
            "tags": self._normalize_tags(self.raw.get("tags")),
            "price": self.raw.get("price"),
            "release_date": self.raw.get("release_date"),
            "review_stats": self.raw.get("review_stats", {}),
            "header_image": self.raw.get("header_image"),
            "store_page": f"https://store.steampowered.com/app/{self.app_id}",
            "platforms": {
                "windows": bool(self.raw.get("windows")),
                "mac": bool(self.raw.get("mac")),
                "linux": bool(self.raw.get("linux")),
            },
            "game_profile": {
                "core_experience": profile.get("core_experience", ""),
                "difficulty": profile.get("difficulty", "unknown"),
                "reflex_demand": profile.get("reflex_demand", "unknown"),
                "strategic_depth": profile.get("strategic_depth", "unknown"),
                "complexity": profile.get("complexity", "unknown"),
                "narrative_focus": profile.get("narrative_focus", "unknown"),
                "mood": profile.get("mood", []),
                "social_style": profile.get("social_style", []),
                "what_players_liked": profile.get("what_players_liked", []),
                "what_players_disliked": profile.get("what_players_disliked", []),
            } if profile else {},
        }

    @staticmethod
    def _normalize_tags(tags: Any) -> list[str]:
        if isinstance(tags, dict):
            return list(tags.keys())[:8]
        if isinstance(tags, list):
            return tags[:8]
        return []

    @staticmethod
    def _stringify_list(value: Any) -> str:
        if not isinstance(value, list):
            return ""
        return " ".join(str(item) for item in value if item)

    @staticmethod
    def _stringify_tags(tags: Any) -> str:
        if isinstance(tags, dict):
            return " ".join(str(tag) for tag in tags.keys())
        if isinstance(tags, list):
            return " ".join(str(tag) for tag in tags)
        return ""

    @staticmethod
    def _clean_text(value: str) -> str:
        value = html.unescape(value)
        value = re.sub(r"<[^>]+>", " ", value)
        value = re.sub(r"\s+", " ", value)
        return value.strip()


class GameSearchEngine:
    """
    SQLite-backed Steam recommender.

    The pipeline is:
    1. load game metadata from SQLite
    2. build searchable metadata documents
    3. retrieve candidates with BM25
    4. rerank with metadata overlap, quality, and constraints
    5. generate a grounded answer with Ollama or a deterministic fallback

    Keep the public `search()` return shape stable so the Flask app and frontend keep working.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.records = self.load_records()
        self.game_profiles = self.load_game_profiles() if ENABLE_GAME_PROFILES else {}
        self.attach_game_profiles()
        self.tokenized_corpus = [self.tokenize(record.searchable_text) for record in self.records]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None
        self.review_stats = self.load_review_stats() if ENABLE_REVIEW_STATS else {}
        self.attach_review_stats()
        self.embedding_matrix = self.load_embedding_matrix() if ENABLE_EMBEDDING_RETRIEVAL else None
        self.faiss_index = self.build_faiss_index()
        self.review_documents = self.load_review_documents() if ENABLE_REVIEW_RETRIEVAL else {}
        self.review_tokenized_corpus = [
            self.tokenize(self.review_documents.get(record.app_id, ""))
            for record in self.records
        ]
        self.review_bm25 = self.build_review_bm25()
        self.current_scores: dict[str, float] = {}
        self.current_metadata_scores: dict[str, float] = {}
        self.current_review_scores: dict[str, float] = {}
        self.current_embedding_scores: dict[str, float] = {}
        self.current_query_plan: dict[str, Any] = {}
        self.current_strategy_plan: dict[str, Any] = {}
        self.current_intent_tokens: set[str] = set()
        self.current_candidate_routes: dict[str, list[str]] = {}
        self.current_route_counts: dict[str, int] = {}
        self.current_timing: dict[str, float] = {}
        self.ollama_client = ollama.Client(timeout=OLLAMA_TIMEOUT_SECONDS)
        self.last_query_planning_mode = "not-run"
        self.last_generation_mode = "not-run"
        self.last_ranking_mode = "deterministic"
        self.current_reviews: dict[str, list[dict[str, Any]]] = {}

    def load_records(self) -> list[GameRecord]:
        records: list[GameRecord] = []

        for app_id, raw in load_games_from_sqlite(self.db_path, MAX_GAMES):
            records.append(GameRecord(app_id=app_id, raw=raw))

        return records

    def load_game_profiles(self) -> dict[str, dict[str, Any]]:
        profile_path = self.resolve_game_profile_path()
        if profile_path is None or not profile_path.exists():
            return {}

        profiles: dict[str, dict[str, Any]] = {}
        try:
            lines = profile_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return {}

        for line in lines:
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

    @staticmethod
    def resolve_game_profile_path() -> Path | None:
        if GAME_PROFILE_PATH_ENV:
            return Path(GAME_PROFILE_PATH_ENV)
        profile_files = sorted(
            REVIEW_CACHE_DIR.glob("game_profiles_model-*.jsonl"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return profile_files[0] if profile_files else None

    def attach_game_profiles(self) -> None:
        if not self.game_profiles:
            return
        for record in self.records:
            profile = self.game_profiles.get(record.app_id)
            if profile:
                record.raw["game_profile"] = profile

    def load_review_documents(self) -> dict[str, str]:
        app_ids = [record.app_id for record in self.records]
        cache_path = self.review_cache_path(app_ids)
        cached_documents = self.load_review_documents_from_cache(cache_path, app_ids)
        if cached_documents is not None:
            return cached_documents

        documents = load_review_documents_from_sqlite(
            self.db_path,
            app_ids,
            REVIEW_INDEX_REVIEWS_PER_GAME,
        )
        self.save_review_documents_to_cache(cache_path, documents)
        return documents

    def review_cache_path(self, app_ids: list[str]) -> Path:
        max_games_label = MAX_GAMES if MAX_GAMES is not None else "all"
        first_app = app_ids[0] if app_ids else "none"
        last_app = app_ids[-1] if app_ids else "none"
        filename = (
            f"review_docs_games-{max_games_label}_reviews-{REVIEW_INDEX_REVIEWS_PER_GAME}"
            f"_first-{first_app}_last-{last_app}.json"
        )
        return REVIEW_CACHE_DIR / filename

    @staticmethod
    def load_review_documents_from_cache(
        cache_path: Path,
        app_ids: list[str],
    ) -> dict[str, str] | None:
        if not cache_path.exists():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("app_ids") != app_ids:
            return None
        documents = payload.get("documents")
        if not isinstance(documents, dict):
            return None
        return {str(app_id): str(document) for app_id, document in documents.items()}

    @staticmethod
    def save_review_documents_to_cache(cache_path: Path, documents: dict[str, str]) -> None:
        REVIEW_CACHE_DIR.mkdir(exist_ok=True)
        payload = {
            "documents": documents,
            "app_ids": list(documents.keys()),
            "reviews_per_game": REVIEW_INDEX_REVIEWS_PER_GAME,
        }
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    def build_review_bm25(self) -> BM25Okapi | None:
        if not self.review_tokenized_corpus:
            return None
        if not any(self.review_tokenized_corpus):
            return None
        return BM25Okapi(self.review_tokenized_corpus)

    def load_embedding_matrix(self) -> np.ndarray | None:
        app_ids = [record.app_id for record in self.records]
        cache_path = self.embedding_cache_path(app_ids)
        cached_matrix = self.load_embedding_matrix_from_cache(cache_path, app_ids)
        if cached_matrix is not None:
            return cached_matrix

        try:
            matrix = self.build_embedding_matrix()
        except Exception:
            return None

        self.save_embedding_matrix_to_cache(cache_path, app_ids, matrix)
        return matrix

    def build_embedding_matrix(self) -> np.ndarray:
        client = ollama.Client(timeout=OLLAMA_TIMEOUT_SECONDS)
        vectors: list[list[float]] = []
        documents = [self.embedding_document(record) for record in self.records]
        for start in range(0, len(documents), EMBEDDING_BATCH_SIZE):
            batch = documents[start : start + EMBEDDING_BATCH_SIZE]
            response = client.embed(model=EMBEDDING_MODEL, input=batch, truncate=True)
            vectors.extend(response.embeddings)
            if EMBEDDING_BUILD_PROGRESS:
                done = min(start + len(batch), len(documents))
                print(f"Embedded {done}/{len(documents)} games", flush=True)
        matrix = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def embedding_cache_path(self, app_ids: list[str]) -> Path:
        max_games_label = MAX_GAMES if MAX_GAMES is not None else "all"
        first_app = app_ids[0] if app_ids else "none"
        last_app = app_ids[-1] if app_ids else "none"
        model_label = EMBEDDING_MODEL.replace(":", "_").replace("/", "_")
        profile_label = self.embedding_profile_cache_label()
        filename = (
            f"embeddings_model-{model_label}_games-{max_games_label}"
            f"_{profile_label}_first-{first_app}_last-{last_app}.npz"
        )
        return REVIEW_CACHE_DIR / filename

    def embedding_profile_cache_label(self) -> str:
        if not ENABLE_GAME_PROFILES:
            return "profiles-off"
        profile_path = self.resolve_game_profile_path()
        if profile_path is None or not profile_path.exists():
            return "profiles-missing"
        try:
            stat = profile_path.stat()
        except OSError:
            return "profiles-unreadable"
        safe_stem = re.sub(r"[^a-zA-Z0-9]+", "-", profile_path.stem).strip("-")[:80]
        return f"profiles-{safe_stem}-size-{stat.st_size}"

    @staticmethod
    def load_embedding_matrix_from_cache(
        cache_path: Path,
        app_ids: list[str],
    ) -> np.ndarray | None:
        if not cache_path.exists():
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as payload:
                cached_app_ids = payload["app_ids"].astype(str).tolist()
                if cached_app_ids != app_ids:
                    return None
                return payload["matrix"].astype(np.float32)
        except (OSError, ValueError, KeyError):
            return None

    @staticmethod
    def save_embedding_matrix_to_cache(
        cache_path: Path,
        app_ids: list[str],
        matrix: np.ndarray,
    ) -> None:
        REVIEW_CACHE_DIR.mkdir(exist_ok=True)
        np.savez_compressed(
            cache_path,
            app_ids=np.array(app_ids, dtype=str),
            matrix=matrix.astype(np.float32),
        )

    @staticmethod
    def embedding_document(record: GameRecord) -> str:
        tags = ", ".join(record._normalize_tags(record.raw.get("tags"))[:12])
        genres = ", ".join(record.raw.get("genres", [])[:6])
        categories = ", ".join(record.raw.get("categories", [])[:8])
        return (
            f"Title: {record.name}. "
            f"Genres: {genres}. "
            f"Tags: {tags}. "
            f"Categories: {categories}. "
            f"Description: {record.short_description}. "
            f"Profile: {record.profile_text}"
        )[:2500]

    def load_review_stats(self) -> dict[str, dict[str, Any]]:
        app_ids = [record.app_id for record in self.records]
        cache_path = self.review_stats_cache_path(app_ids)
        cached_stats = self.load_review_stats_from_cache(cache_path, app_ids)
        if cached_stats is not None:
            return cached_stats

        stats = load_review_stats_from_sqlite(
            self.db_path,
            app_ids,
            REVIEW_STATS_RECENT_DAYS,
        )
        self.save_review_stats_to_cache(cache_path, app_ids, stats)
        return stats

    def attach_review_stats(self) -> None:
        for record in self.records:
            stats = dict(self.review_stats.get(record.app_id, {}))
            global_positive = int(record.raw.get("positive") or 0)
            global_negative = int(record.raw.get("negative") or 0)
            stats["global_positive_count"] = global_positive
            stats["global_negative_count"] = global_negative
            stats["global_review_count"] = global_positive + global_negative
            stats["recommendations"] = int(record.raw.get("recommendations") or 0)
            record.raw["review_stats"] = stats

    def review_stats_cache_path(self, app_ids: list[str]) -> Path:
        max_games_label = MAX_GAMES if MAX_GAMES is not None else "all"
        first_app = app_ids[0] if app_ids else "none"
        last_app = app_ids[-1] if app_ids else "none"
        filename = (
            f"review_stats_games-{max_games_label}_days-{REVIEW_STATS_RECENT_DAYS}"
            f"_first-{first_app}_last-{last_app}.json"
        )
        return REVIEW_STATS_CACHE_DIR / filename

    @staticmethod
    def load_review_stats_from_cache(
        cache_path: Path,
        app_ids: list[str],
    ) -> dict[str, dict[str, Any]] | None:
        if not cache_path.exists():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("app_ids") != app_ids:
            return None
        stats = payload.get("stats")
        if not isinstance(stats, dict):
            return None
        return stats

    @staticmethod
    def save_review_stats_to_cache(
        cache_path: Path,
        app_ids: list[str],
        stats: dict[str, dict[str, Any]],
    ) -> None:
        REVIEW_STATS_CACHE_DIR.mkdir(exist_ok=True)
        payload = {
            "recent_days": REVIEW_STATS_RECENT_DAYS,
            "app_ids": app_ids,
            "stats": stats,
        }
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    def search(self, query: str) -> dict[str, Any]:
        search_started = time.perf_counter()
        self.current_timing = {}
        self.current_strategy_plan = self.route_strategy(query)

        step_started = time.perf_counter()
        candidates = self.retrieve_candidates(query)
        self.record_timing("retrieve_candidates", step_started)

        step_started = time.perf_counter()
        ranked_matches = self.rank_candidates(query, candidates)
        self.record_timing("rank_candidates", step_started)

        step_started = time.perf_counter()
        self.current_reviews = self.load_reviews_for_matches(ranked_matches)
        self.record_timing("load_review_snippets", step_started)

        step_started = time.perf_counter()
        answer = self.generate_answer(query, ranked_matches)
        self.record_timing("generate_answer", step_started)
        self.record_timing("total_search", search_started)

        results = []
        for record, score in ranked_matches:
            result = record.to_result(score)
            result["candidate_routes"] = self.current_candidate_routes.get(record.app_id, [])
            result["route_evidence"] = self.route_evidence_text(record.app_id)
            results.append(result)

        return {
            "matches": results,
            "answer": answer,
            "meta": {
                "indexed_games": len(self.records),
                "retrieval_mode": "bm25-metadata",
                "generation_mode": self.last_generation_mode,
                "ranking_mode": self.last_ranking_mode,
                "query_planning_mode": self.last_query_planning_mode,
                "llm_query_planning_enabled": ENABLE_LLM_QUERY_PLANNING,
                "llm_concept_expansion_enabled": ENABLE_LLM_CONCEPT_EXPANSION,
                "strategy_router_enabled": ENABLE_STRATEGY_ROUTER,
                "llm_strategy_router_enabled": ENABLE_LLM_STRATEGY_ROUTER,
                "strategy_plan": self.current_strategy_plan,
                "query_plan": self.current_query_plan,
                "candidate_route_counts": self.current_route_counts,
                "candidate_routes": self.current_candidate_routes,
                "ollama_model": OLLAMA_MODEL,
                "ollama_temperature": OLLAMA_TEMPERATURE,
                "llm_rerank_enabled": ENABLE_LLM_RERANK,
                "effective_llm_rerank_enabled": ENABLE_LLM_RERANK and self.strategy_enabled("use_llm_rerank"),
                "llm_rerank_candidate_count": LLM_RERANK_CANDIDATE_COUNT,
                "llm_answer_enabled": ENABLE_LLM_ANSWER,
                "timing_seconds": self.current_timing if ENABLE_TIMING_DIAGNOSTICS else {},
                "max_games": MAX_GAMES if MAX_GAMES is not None else "all",
                "review_retrieval_enabled": ENABLE_REVIEW_RETRIEVAL,
                "effective_review_retrieval_enabled": ENABLE_REVIEW_RETRIEVAL and self.strategy_enabled("use_review_retrieval"),
                "embedding_retrieval_enabled": ENABLE_EMBEDDING_RETRIEVAL,
                "effective_embedding_retrieval_enabled": ENABLE_EMBEDDING_RETRIEVAL and self.strategy_enabled("use_embedding_retrieval"),
                "embedding_model": EMBEDDING_MODEL,
                "embedding_backend": EMBEDDING_BACKEND,
                "embedding_backend_active": "faiss" if self.faiss_index is not None else "numpy",
                "embedding_retrieval_available": self.embedding_matrix is not None,
                "embedding_retrieval_weight": EMBEDDING_RETRIEVAL_WEIGHT,
                "review_index_reviews_per_game": REVIEW_INDEX_REVIEWS_PER_GAME,
                "metadata_retrieval_weight": METADATA_RETRIEVAL_WEIGHT,
                "review_retrieval_weight": REVIEW_RETRIEVAL_WEIGHT,
                "reviews_per_game": REVIEWS_PER_GAME,
                "review_stats_enabled": ENABLE_REVIEW_STATS,
                "review_stats_recent_days": REVIEW_STATS_RECENT_DAYS,
                "game_profiles_enabled": ENABLE_GAME_PROFILES,
                "game_profiles_loaded": len(self.game_profiles),
                "note": "Hybrid BM25 retrieval over metadata and per-game review documents, plus metadata reranking. Answer generation uses Ollama with selected review snippets when available, otherwise a deterministic fallback.",
            },
        }

    def route_strategy(self, query: str) -> dict[str, Any]:
        deterministic_plan = self.deterministic_strategy_plan(query)
        if not ENABLE_STRATEGY_ROUTER:
            plan = dict(deterministic_plan)
            plan["source"] = "disabled"
            plan["strategy"] = "configured_pipeline"
            plan["reason"] = "Strategy router disabled; using global environment flags."
            return plan

        plan = deterministic_plan
        if (
            ENABLE_LLM_STRATEGY_ROUTER
            and deterministic_plan.get("confidence", 0.0) < STRATEGY_ROUTER_LLM_THRESHOLD
        ):
            try:
                llm_plan = self.llm_strategy_plan(query, deterministic_plan)
                plan = self.merge_strategy_plans(deterministic_plan, llm_plan)
            except Exception as exc:
                plan = dict(deterministic_plan)
                plan["source"] = f"deterministic-fallback: {type(exc).__name__}"

        plan["use_llm_query_planning"] = bool(plan.get("use_llm_query_planning")) and ENABLE_LLM_QUERY_PLANNING
        plan["use_llm_concept_expansion"] = (
            bool(plan.get("use_llm_concept_expansion"))
            and ENABLE_LLM_CONCEPT_EXPANSION
        )
        plan["use_embedding_retrieval"] = (
            bool(plan.get("use_embedding_retrieval"))
            and ENABLE_EMBEDDING_RETRIEVAL
            and self.embedding_matrix is not None
        )
        plan["use_review_retrieval"] = (
            bool(plan.get("use_review_retrieval"))
            and ENABLE_REVIEW_RETRIEVAL
            and self.review_bm25 is not None
        )
        plan["use_llm_rerank"] = bool(plan.get("use_llm_rerank")) and ENABLE_LLM_RERANK
        plan["profiles_available"] = ENABLE_GAME_PROFILES and bool(self.game_profiles)
        plan["requested_profiles"] = bool(plan.get("prefer_profiles"))
        plan["use_profiles"] = bool(plan.get("prefer_profiles")) and plan["profiles_available"]
        return plan

    def abstract_semantic_score(self, query: str) -> "float | None":
        """Contrastive margin sim(abstract anchor) - sim(concrete anchor).

        Positive => the query reads as an abstract/preference request; negative
        => concrete franchise/sport/popularity. Returns None when embedding
        routing is disabled or embeddings are unavailable so the caller falls
        back to keyword matching.
        """
        if not ENABLE_EMBEDDING_ROUTER:
            return None
        cache = getattr(self, "_router_embed_cache", None)
        if cache is None:
            cache = {}
            self._router_embed_cache = cache

        def embed(text: str):
            key = text.strip().lower()
            if key in cache:
                return cache[key]
            try:
                response = self.ollama_client.embed(model=EMBEDDING_MODEL, input=text, truncate=True)
            except Exception:
                return None
            if not response.embeddings:
                return None
            vector = np.array(response.embeddings[0], dtype=np.float32)
            norm = np.linalg.norm(vector)
            if norm == 0:
                return None
            vector = vector / norm
            cache[key] = vector
            return vector

        query_vec = embed(query)
        abstract_vec = embed(ABSTRACT_ROUTER_ANCHOR)
        concrete_vec = embed(CONCRETE_ROUTER_ANCHOR)
        if query_vec is None or abstract_vec is None or concrete_vec is None:
            return None
        return float(np.dot(query_vec, abstract_vec) - np.dot(query_vec, concrete_vec))

    def deterministic_strategy_plan(self, query: str) -> dict[str, Any]:
        tokens = set(self.tokenize(query))
        fallback_plan = self.fallback_query_plan(query)
        keyword_profiles_signal = bool(
            tokens
            & {
                "reflex",
                "reflexes",
                "demanding",
                "mental",
                "mentally",
                "complex",
                "complexity",
                "strategic",
                "strategy",
                "systems",
                "choices",
                "choice",
                "story",
                "narrative",
                "combat",
                "progression",
                "survive",
                "survival",
                "scarce",
                "resources",
            }
        )
        # Semantic fallback: if keywords miss, let an embedding similarity to the
        # abstract concept anchor still route paraphrased abstract queries.
        abstract_score = self.abstract_semantic_score(query)
        embedding_profiles_signal = (
            abstract_score is not None and abstract_score >= EMBEDDING_ROUTER_THRESHOLD
        )
        has_profiles_signal = keyword_profiles_signal or embedding_profiles_signal
        profiles_signal_source = (
            "keyword"
            if keyword_profiles_signal
            else "embedding"
            if embedding_profiles_signal
            else "none"
        )
        # The >=5 token guard exists to avoid keyword false positives on terse
        # queries; an embedding match has already judged the query abstract, so
        # let it through regardless of (stopword-stripped) length.
        long_enough = len(tokens) >= 5 or embedding_profiles_signal
        has_reference = bool(fallback_plan.get("referenced_entities"))
        has_sport = bool(self.detect_sport_intents(tokens) or self.is_football_management_query_tokens(tokens))
        has_popularity = fallback_plan.get("needs_popularity") or self.requests_popular(tokens)

        base = {
            "strategy": "quality_plus_default",
            "source": "deterministic",
            "confidence": 0.55,
            "use_llm_query_planning": True,
            "use_llm_concept_expansion": False,
            "use_embedding_retrieval": True,
            "use_review_retrieval": False,
            "use_llm_rerank": True,
            "prefer_profiles": False,
            "reason": "Default to LLM planning, metadata/embedding retrieval, and LLM reranking.",
        }

        if self.is_vehicle_football_query_tokens(tokens):
            return {
                **base,
                "strategy": "hybrid_vehicle_soccer",
                "confidence": 0.95,
                "use_llm_query_planning": True,
                "use_embedding_retrieval": True,
                "prefer_profiles": False,
                "reason": "Vehicle plus football/soccer is a composed concept; avoid ordinary FIFA/EA football routing.",
            }

        if self.is_football_management_query_tokens(tokens):
            return {
                **base,
                "strategy": "football_management",
                "confidence": 0.92,
                "use_llm_query_planning": True,
                "use_embedding_retrieval": True,
                "reason": "Football/soccer plus management terms should route to sports management, not direct match play.",
            }

        if self.is_generic_popularity_query(query):
            return {
                **base,
                "strategy": "global_popularity",
                "confidence": 0.9,
                "use_embedding_retrieval": False,
                "reason": "Generic popularity works best with global popularity and review/reception signals.",
            }

        if has_sport and has_popularity:
            return {
                **base,
                "strategy": "popular_sport",
                "confidence": 0.88,
                "use_embedding_retrieval": False,
                "reason": "Popular sport prompts benefit from canonical title/franchise hints and popularity-aware reranking.",
            }

        if has_reference:
            return {
                **base,
                "strategy": "cultural_reference",
                "confidence": 0.82,
                "use_embedding_retrieval": False,
                "reason": "Named cultural references usually need LLM title/franchise inference more than profile search.",
            }

        if has_profiles_signal and long_enough:
            return {
                **base,
                "strategy": "abstract_profile_semantic",
                "confidence": 0.78,
                "use_llm_concept_expansion": True,
                "use_embedding_retrieval": True,
                "prefer_profiles": True,
                "profiles_signal_source": profiles_signal_source,
                "abstract_score": round(abstract_score, 3) if abstract_score is not None else None,
                "reason": "Abstract preference/constraint language benefits from profile fields and semantic retrieval.",
            }

        if len(tokens) <= 3:
            return {
                **base,
                "strategy": "short_ambiguous",
                "confidence": 0.45,
                "reason": "Short query has limited evidence; LLM router may refine if enabled.",
            }

        return base

    def llm_strategy_plan(self, query: str, deterministic_plan: dict[str, Any]) -> dict[str, Any]:
        content = self.call_ollama(
            [
                {
                    "role": "system",
                    "content": (
                        "You choose retrieval strategy for a Steam game recommender. "
                        "Do not rewrite the query and do not recommend games. "
                        "Choose which retrieval/planning tools should be active."
                    ),
                },
                {"role": "user", "content": self.build_strategy_router_prompt(query, deterministic_plan)},
            ],
            json_format=True,
            num_predict=180,
        )
        payload = json.loads(content)
        allowed_strategies = {
            "quality_plus_default",
            "global_popularity",
            "popular_sport",
            "cultural_reference",
            "abstract_profile_semantic",
            "hybrid_vehicle_soccer",
            "football_management",
            "explicit_keyword",
            "short_ambiguous",
        }
        strategy = str(payload.get("strategy") or deterministic_plan["strategy"]).lower().strip()
        if strategy not in allowed_strategies:
            strategy = deterministic_plan["strategy"]
        return {
            "strategy": strategy,
            "source": f"llm:{OLLAMA_MODEL}",
            "confidence": self.parse_float(payload.get("confidence"), deterministic_plan.get("confidence", 0.5)),
            "use_llm_query_planning": self.parse_bool(payload.get("use_llm_query_planning"), True),
            "use_llm_concept_expansion": self.parse_bool(payload.get("use_llm_concept_expansion"), False),
            "use_embedding_retrieval": self.parse_bool(payload.get("use_embedding_retrieval"), True),
            "use_review_retrieval": self.parse_bool(payload.get("use_review_retrieval"), False),
            "use_llm_rerank": self.parse_bool(payload.get("use_llm_rerank"), True),
            "prefer_profiles": self.parse_bool(payload.get("prefer_profiles"), False),
            "reason": str(payload.get("reason") or "").strip()[:300],
        }

    @staticmethod
    def build_strategy_router_prompt(query: str, deterministic_plan: dict[str, Any]) -> str:
        return (
            "User request:\n"
            f"{query}\n\n"
            "Choose one strategy and tool switches. Router rules:\n"
            "- popular/franchise/sport/famous-title queries usually prefer LLM query planning, popularity/reception, and LLM reranking.\n"
            "- abstract preference queries about reflex demand, mental difficulty, complexity, narrative choice, survival/resource pressure, or progression prefer profiles and embeddings.\n"
            "- short hybrid concepts such as car football must preserve the composed meaning.\n"
            "- review retrieval is noisy; use it only when player-language evidence is clearly helpful.\n"
            "- concept expansion can help abstract intent, but avoid it for obvious sport, franchise, or generic popularity queries.\n\n"
            f"Deterministic draft: {json.dumps(deterministic_plan, ensure_ascii=False)}\n\n"
            "Return strict JSON only with this schema:\n"
            "{"
            '"strategy":"quality_plus_default|global_popularity|popular_sport|cultural_reference|abstract_profile_semantic|hybrid_vehicle_soccer|football_management|explicit_keyword|short_ambiguous",'
            '"confidence":0.0,'
            '"use_llm_query_planning":true,'
            '"use_llm_concept_expansion":false,'
            '"use_embedding_retrieval":true,'
            '"use_review_retrieval":false,'
            '"use_llm_rerank":true,'
            '"prefer_profiles":false,'
            '"reason":"brief"'
            "}"
        )

    @staticmethod
    def merge_strategy_plans(
        deterministic_plan: dict[str, Any],
        llm_plan: dict[str, Any],
    ) -> dict[str, Any]:
        if deterministic_plan.get("confidence", 0.0) >= 0.9:
            merged = dict(deterministic_plan)
            merged["source"] = f"{deterministic_plan.get('source')} guarded-over-llm"
            return merged
        merged = dict(deterministic_plan)
        merged.update(llm_plan)
        return merged

    @staticmethod
    def parse_float(value: Any, fallback: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return fallback
        return max(0.0, min(parsed, 1.0))

    def strategy_enabled(self, key: str) -> bool:
        if not ENABLE_STRATEGY_ROUTER:
            return True
        if not self.current_strategy_plan:
            return True
        return bool(self.current_strategy_plan.get(key, True))

    def record_timing(self, name: str, started: float) -> None:
        if ENABLE_TIMING_DIAGNOSTICS:
            self.current_timing[name] = round(time.perf_counter() - started, 4)

    def load_reviews_for_matches(
        self, matches: list[tuple[GameRecord, float]]
    ) -> dict[str, list[dict[str, Any]]]:
        app_ids = [record.app_id for record, _ in matches]
        return load_review_snippets_from_sqlite(self.db_path, app_ids, REVIEWS_PER_GAME)

    def retrieve_candidates(self, query: str) -> list[GameRecord]:
        """
        Retrieve candidate games with hybrid BM25 over metadata and reviews.
        """
        query_plan = self.plan_query(query)
        expanded_query = query_plan["search_query"]
        query_tokens = self.tokenize(expanded_query)
        intent_tokens = set(query_tokens) | set(self.tokenize(query))
        self.current_intent_tokens = intent_tokens
        if not self.records or not self.bm25 or not query_tokens:
            return []

        metadata_scores = self.bm25.get_scores(query_tokens)
        review_scores = (
            self.review_bm25.get_scores(query_tokens)
            if self.review_bm25 is not None and self.strategy_enabled("use_review_retrieval")
            else [0.0 for _ in self.records]
        )
        embedding_scores = (
            self.embedding_scores(expanded_query)
            if self.strategy_enabled("use_embedding_retrieval")
            else None
        )
        max_metadata = max(metadata_scores, default=0.0)
        max_review = max(review_scores, default=0.0)
        combined_scores = []
        for index in range(len(self.records)):
            normalized_metadata = metadata_scores[index] / max_metadata if max_metadata > 0 else 0.0
            normalized_review = review_scores[index] / max_review if max_review > 0 else 0.0
            normalized_embedding = embedding_scores[index] if embedding_scores is not None else 0.0
            active_metadata_weight = METADATA_RETRIEVAL_WEIGHT
            active_review_weight = REVIEW_RETRIEVAL_WEIGHT if self.review_bm25 is not None else 0.0
            active_embedding_weight = EMBEDDING_RETRIEVAL_WEIGHT if embedding_scores is not None else 0.0
            total_weight = active_metadata_weight + active_review_weight + active_embedding_weight
            if total_weight <= 0:
                total_weight = 1.0
            combined_scores.append(
                (
                    active_metadata_weight * normalized_metadata
                    + active_review_weight * normalized_review
                    + active_embedding_weight * normalized_embedding
                )
                / total_weight
            )

        excluded_terms = query_plan["excluded_title_terms"]
        text_indexes = self.collect_text_candidate_indexes(combined_scores, excluded_terms)
        embedding_indexes = self.collect_embedding_candidate_indexes(embedding_scores, excluded_terms)
        llm_title_indexes = self.collect_llm_title_suggestion_candidate_indexes(query_plan, excluded_terms)
        structured_indexes = self.collect_structured_candidate_indexes(intent_tokens, excluded_terms)
        popularity_indexes = self.collect_popularity_candidate_indexes(intent_tokens, excluded_terms)
        global_popularity_indexes = self.collect_global_popularity_candidate_indexes(query_plan, excluded_terms)
        top_indexes = self.merge_candidate_routes(
            [
                ("text", text_indexes),
                ("embedding", embedding_indexes),
                ("llm_title_suggestion", llm_title_indexes),
                ("structured_intent", structured_indexes),
                ("popularity_category", popularity_indexes),
                ("global_popularity", global_popularity_indexes),
            ],
            combined_scores,
        )

        self.current_scores = {
            self.records[index].app_id: float(combined_scores[index])
            for index in top_indexes
        }
        self.current_metadata_scores = {
            self.records[index].app_id: float(metadata_scores[index])
            for index in top_indexes
        }
        self.current_review_scores = {
            self.records[index].app_id: float(review_scores[index])
            for index in top_indexes
        }
        self.current_embedding_scores = {
            self.records[index].app_id: float(embedding_scores[index])
            for index in top_indexes
        } if embedding_scores is not None else {}
        return [self.records[index] for index in top_indexes]

    def embedding_scores(self, query: str) -> np.ndarray | None:
        if self.embedding_matrix is None:
            return None
        try:
            response = self.ollama_client.embed(model=EMBEDDING_MODEL, input=query, truncate=True)
        except Exception:
            return None
        if not response.embeddings:
            return None
        query_vector = np.array(response.embeddings[0], dtype=np.float32)
        norm = np.linalg.norm(query_vector)
        if norm == 0:
            return None
        query_vector = query_vector / norm
        scores = self.search_embedding_scores(query_vector)
        return (scores + 1.0) / 2.0

    def build_faiss_index(self) -> Any | None:
        if self.embedding_matrix is None or EMBEDDING_BACKEND != "faiss":
            return None
        try:
            import faiss
        except ImportError:
            return None
        index = faiss.IndexFlatIP(self.embedding_matrix.shape[1])
        index.add(self.embedding_matrix)
        return index

    def search_embedding_scores(self, query_vector: np.ndarray) -> np.ndarray:
        if self.faiss_index is None:
            return self.embedding_matrix @ query_vector

        top_k = min(DEFAULT_CANDIDATE_COUNT * RETRIEVAL_POOL_MULTIPLIER, len(self.records))
        distances, indexes = self.faiss_index.search(
            query_vector.reshape(1, -1).astype(np.float32),
            top_k,
        )
        scores = np.zeros(len(self.records), dtype=np.float32)
        for score, index in zip(distances[0], indexes[0]):
            if index >= 0:
                scores[index] = score
        return scores

    def collect_text_candidate_indexes(
        self,
        combined_scores: list[float],
        excluded_terms: list[str],
    ) -> list[int]:
        ranked_indexes = sorted(
            range(len(combined_scores)),
            key=lambda index: combined_scores[index],
            reverse=True,
        )
        return [
            index
            for index in ranked_indexes[:TEXT_ROUTE_POOL_SIZE]
            if combined_scores[index] > 0
            and not self.record_matches_excluded_terms(self.records[index], excluded_terms)
        ]

    def collect_embedding_candidate_indexes(
        self,
        embedding_scores: np.ndarray | None,
        excluded_terms: list[str],
        limit: int = EMBEDDING_ROUTE_POOL_SIZE,
    ) -> list[int]:
        if embedding_scores is None:
            return []
        ranked_indexes = sorted(
            range(len(embedding_scores)),
            key=lambda index: float(embedding_scores[index]),
            reverse=True,
        )
        return [
            index
            for index in ranked_indexes[:limit]
            if float(embedding_scores[index]) > 0
            and not self.record_matches_excluded_terms(self.records[index], excluded_terms)
        ]

    def collect_structured_candidate_indexes(
        self,
        query_tokens: set[str],
        excluded_terms: list[str],
        limit: int = STRUCTURED_ROUTE_POOL_SIZE,
    ) -> list[int]:
        structured_intents = self.detect_structured_intents(query_tokens)
        if not structured_intents:
            return []

        structured_indexes = []
        for index, record in enumerate(self.records):
            if self.record_matches_excluded_terms(record, excluded_terms):
                continue
            if any(self.record_matches_structured_intent(record, intent) for intent in structured_intents):
                structured_indexes.append(index)

        structured_indexes.sort(
            key=lambda index: (
                self.structured_intent_bonus(query_tokens, self.records[index]),
                self.popularity_score(self.records[index]),
                self.quality_score(self.records[index]),
            ),
            reverse=True,
        )
        return structured_indexes[:limit]

    def collect_llm_title_suggestion_candidate_indexes(
        self,
        query_plan: dict[str, Any],
        excluded_terms: list[str],
        limit: int = LLM_TITLE_SUGGESTION_ROUTE_POOL_SIZE,
    ) -> list[int]:
        suggested_terms = query_plan.get("suggested_title_terms", [])
        if not isinstance(suggested_terms, list):
            return []

        normalized_terms = [
            str(term).lower().strip()
            for term in suggested_terms
            if str(term).strip()
        ]
        if not normalized_terms:
            return []

        matched_indexes = []
        for index, record in enumerate(self.records):
            if self.record_matches_excluded_terms(record, excluded_terms):
                continue
            if self.record_title_matches_terms(record, normalized_terms):
                matched_indexes.append(index)

        matched_indexes.sort(
            key=lambda index: (
                self.popularity_score(self.records[index]),
                self.quality_score(self.records[index]),
            ),
            reverse=True,
        )
        return matched_indexes[:limit]

    @classmethod
    def record_title_matches_terms(cls, record: GameRecord, terms: list[str]) -> bool:
        for term in terms:
            if cls.text_matches_term(record.name, term):
                return True
        return False

    @staticmethod
    def loose_text(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    @classmethod
    def text_matches_term(cls, value: str, term: str) -> bool:
        loose_value = cls.loose_text(value)
        loose_term = cls.loose_text(term)
        if not loose_value or not loose_term:
            return False
        if " " in loose_term:
            return loose_term in loose_value
        if len(loose_term) <= 3:
            return loose_term in loose_value.split()
        return loose_term in loose_value

    def collect_popularity_candidate_indexes(
        self,
        query_tokens: set[str],
        excluded_terms: list[str],
        limit: int = POPULARITY_ROUTE_POOL_SIZE,
    ) -> list[int]:
        structured_intents = self.detect_structured_intents(query_tokens)
        if not structured_intents or not self.requests_popular(query_tokens):
            return []

        popularity_indexes = []
        for index, record in enumerate(self.records):
            if self.record_matches_excluded_terms(record, excluded_terms):
                continue
            if any(self.record_matches_structured_intent(record, intent) for intent in structured_intents):
                popularity_indexes.append(index)

        popularity_indexes.sort(
            key=lambda index: (
                self.popularity_score(self.records[index]),
                self.quality_score(self.records[index]),
                self.structured_intent_bonus(query_tokens, self.records[index]),
            ),
            reverse=True,
        )
        return popularity_indexes[:limit]

    def collect_global_popularity_candidate_indexes(
        self,
        query_plan: dict[str, Any],
        excluded_terms: list[str],
        limit: int = GLOBAL_POPULARITY_ROUTE_POOL_SIZE,
    ) -> list[int]:
        if not query_plan.get("needs_popularity") or not self.is_generic_popularity_query(
            str(query_plan.get("original_query") or query_plan.get("search_query") or "")
        ):
            return []

        popularity_indexes = [
            index
            for index, record in enumerate(self.records)
            if not self.record_matches_excluded_terms(record, excluded_terms)
        ]
        popularity_indexes.sort(
            key=lambda index: (
                self.raw_popularity_count(self.records[index]),
                self.popularity_score(self.records[index]),
                self.quality_score(self.records[index]),
            ),
            reverse=True,
        )
        return popularity_indexes[:limit]

    def merge_candidate_routes(
        self,
        route_indexes: list[tuple[str, list[int]]],
        combined_scores: list[float],
    ) -> list[int]:
        merged = []
        protected = []
        seen = set()
        route_map: dict[str, list[str]] = {}
        route_counts: dict[str, int] = {}

        for route, indexes in route_indexes:
            route_counts[route] = len(indexes)
            for index in indexes:
                app_id = self.records[index].app_id
                route_map.setdefault(app_id, []).append(route)
            if route != "text":
                for index in indexes[:NON_TEXT_ROUTE_PROTECTED_SIZE]:
                    if index in protected:
                        continue
                    protected.append(index)

        for index in protected:
            if index in seen:
                continue
            merged.append(index)
            seen.add(index)

        for _, indexes in route_indexes:
            for index in indexes:
                if index in seen:
                    continue
                merged.append(index)
                seen.add(index)

        protected_selected = merged[: len(protected)]
        remaining = merged[len(protected):]
        remaining.sort(
            key=lambda index: (
                len(route_map.get(self.records[index].app_id, [])),
                combined_scores[index],
                self.popularity_score(self.records[index]),
            ),
            reverse=True,
        )
        selected = (protected_selected + remaining)[:DEFAULT_CANDIDATE_COUNT]
        selected_app_ids = {self.records[index].app_id for index in selected}
        self.current_candidate_routes = {
            app_id: routes
            for app_id, routes in route_map.items()
            if app_id in selected_app_ids
        }
        self.current_route_counts = route_counts
        return selected

    def add_structured_candidate_indexes(
        self,
        query_tokens: set[str],
        current_indexes: list[int],
        excluded_terms: list[str],
    ) -> list[int]:
        structured_intents = self.detect_structured_intents(query_tokens)
        if not structured_intents:
            return current_indexes

        structured_indexes = []
        for index, record in enumerate(self.records):
            if self.record_matches_excluded_terms(record, excluded_terms):
                continue
            if any(self.record_matches_structured_intent(record, intent) for intent in structured_intents):
                structured_indexes.append(index)

        structured_indexes.sort(
            key=lambda index: (
                self.structured_intent_bonus(query_tokens, self.records[index]),
                self.popularity_score(self.records[index]),
            ),
            reverse=True,
        )
        merged = structured_indexes[:30] + current_indexes
        deduped = []
        seen = set()
        for index in merged:
            if index in seen:
                continue
            deduped.append(index)
            seen.add(index)
        return deduped

    @classmethod
    def detect_structured_intents(cls, query_tokens: set[str]) -> list[tuple[str, str]]:
        intents: list[tuple[str, str]] = []
        intents.extend(("sport", sport) for sport in cls.detect_sport_intents(query_tokens))
        intents.extend(("category", category) for category in cls.detect_category_intents(query_tokens))
        return intents

    @classmethod
    def detect_sport_intents(cls, query_tokens: set[str]) -> list[str]:
        intents = []
        if cls.is_vehicle_football_query_tokens(query_tokens) or cls.is_football_management_query_tokens(query_tokens):
            return intents

        basketball = bool(query_tokens & SPORT_INTENTS["basketball"]["triggers"])
        american_football = bool(query_tokens & SPORT_INTENTS["american_football"]["triggers"])
        soccer = bool(query_tokens & SPORT_INTENTS["soccer"]["triggers"] and not american_football)

        if basketball:
            intents.append("basketball")

        if american_football:
            intents.append("american_football")

        if soccer:
            intents.append("soccer")

        if not intents and query_tokens & SPORT_INTENTS["general_sports"]["triggers"]:
            intents.append("general_sports")

        return intents

    @staticmethod
    def is_vehicle_football_query_tokens(query_tokens: set[str]) -> bool:
        vehicle_terms = {"car", "cars", "vehicle", "vehicles", "driving", "drive"}
        football_terms = {"football", "soccer"}
        return bool(query_tokens & vehicle_terms) and bool(query_tokens & football_terms)

    @classmethod
    def is_vehicle_football_query(cls, query: str) -> bool:
        return cls.is_vehicle_football_query_tokens(set(cls.tokenize(query)))

    @staticmethod
    def is_football_management_query_tokens(query_tokens: set[str]) -> bool:
        management_terms = {"manage", "manager", "management", "club", "team", "coach", "coaching"}
        football_terms = {"football", "soccer"}
        playing_terms = {"playing", "play", "matches", "match"}
        return bool(query_tokens & football_terms) and (
            bool(query_tokens & management_terms)
            or (bool(query_tokens & {"instead"}) and bool(query_tokens & playing_terms))
        )

    @classmethod
    def is_football_management_query(cls, query: str) -> bool:
        return cls.is_football_management_query_tokens(set(cls.tokenize(query)))

    @classmethod
    def detect_category_intents(cls, query_tokens: set[str]) -> list[str]:
        intents = []
        difficult_context = bool(query_tokens & CATEGORY_INTENTS["difficult"]["triggers"])
        negated_difficulty = cls.has_negated_difficulty(query_tokens)
        for name, intent in CATEGORY_INTENTS.items():
            if not query_tokens & intent["triggers"]:
                continue
            if name == "difficult" and negated_difficulty:
                continue
            if name == "relaxing" and difficult_context and not query_tokens & {"relaxing", "relax", "cozy", "chill"}:
                continue
            intents.append(name)
        return intents

    @staticmethod
    def has_negated_difficulty(query_tokens: set[str]) -> bool:
        difficulty_terms = {"hard", "difficult", "challenging", "punishing"}
        negation_terms = {"not", "too", "easy", "easier", "accessible", "casual"}
        return bool(query_tokens & difficulty_terms) and bool(query_tokens & negation_terms)

    @classmethod
    def record_matches_structured_intent(cls, record: GameRecord, intent: tuple[str, str]) -> bool:
        intent_type, name = intent
        if intent_type == "sport":
            return cls.record_matches_sport_intent(record, name)
        if intent_type == "category":
            return cls.record_matches_category_intent(record, name)
        return False

    @classmethod
    def record_matches_sport_intent(cls, record: GameRecord, sport: str) -> bool:
        intent = SPORT_INTENTS.get(sport)
        if not intent:
            return False
        title_terms = intent.get("canonical_title_terms", set())
        return (
            any(cls.text_matches_term(record.name, term) for term in title_terms)
            or any(cls.record_matches_sport(record, term) for term in intent["match_terms"])
        )

    @classmethod
    def record_matches_category_intent(cls, record: GameRecord, category: str) -> bool:
        intent = CATEGORY_INTENTS.get(category)
        if not intent:
            return False
        title_terms = intent.get("canonical_title_terms", set())
        return (
            any(cls.text_matches_term(record.name, term) for term in title_terms)
            or any(cls.record_matches_sport(record, term) for term in intent["match_terms"])
        )

    @staticmethod
    def record_matches_sport(record: GameRecord, sport: str) -> bool:
        if GameSearchEngine.text_matches_term(record.name, sport):
            return True
        tags = " ".join(record._normalize_tags(record.raw.get("tags")))
        genres = " ".join(record.raw.get("genres", []))
        categories = " ".join(record.raw.get("categories", []))
        return (
            GameSearchEngine.text_matches_term(tags, sport)
            or GameSearchEngine.text_matches_term(genres, sport)
            or GameSearchEngine.text_matches_term(categories, sport)
        )

    def plan_query(self, query: str) -> dict[str, Any]:
        step_started = time.perf_counter()
        fallback_plan = self.fallback_query_plan(query)
        use_llm_query_planning = ENABLE_LLM_QUERY_PLANNING and self.strategy_enabled("use_llm_query_planning")
        use_llm_concept_expansion = (
            ENABLE_LLM_CONCEPT_EXPANSION
            and self.strategy_enabled("use_llm_concept_expansion")
        )
        if not use_llm_query_planning:
            if use_llm_concept_expansion and self.should_use_llm_concept_expansion(query, fallback_plan):
                try:
                    plan = self.apply_llm_concept_expansion(query, fallback_plan)
                    self.last_query_planning_mode = f"concept-llm:{OLLAMA_MODEL}"
                    self.current_query_plan = plan
                    self.record_timing("llm_query_planning", step_started)
                    return plan
                except Exception as exc:
                    self.last_query_planning_mode = f"fallback-concept: {type(exc).__name__}"
                    self.current_query_plan = fallback_plan
                    self.record_timing("llm_query_planning", step_started)
                    return fallback_plan
            self.last_query_planning_mode = "fallback-disabled"
            self.current_query_plan = fallback_plan
            self.record_timing("llm_query_planning", step_started)
            return fallback_plan

        try:
            content = self.call_ollama(
                [
                    {
                        "role": "system",
                        "content": (
                            "You transform user game recommendation requests into retrieval plans. "
                            "Return strict JSON only. Suggest title/franchise terms only for retrieval; "
                            "do not write the final recommendation."
                        ),
                    },
                    {"role": "user", "content": self.build_query_planning_prompt(query)},
                ],
                json_format=True,
                num_predict=520,
            )
            plan = self.parse_query_plan(content, fallback_plan, query)
        except Exception as exc:
            self.last_query_planning_mode = f"fallback: {type(exc).__name__}"
            self.current_query_plan = fallback_plan
            self.record_timing("llm_query_planning", step_started)
            return fallback_plan

        if use_llm_concept_expansion and self.should_use_llm_concept_expansion(query, plan):
            try:
                plan = self.apply_llm_concept_expansion(query, plan)
                self.last_query_planning_mode = f"llm+concept:{OLLAMA_MODEL}"
            except Exception:
                self.last_query_planning_mode = f"llm:{OLLAMA_MODEL}"
        else:
            self.last_query_planning_mode = f"llm:{OLLAMA_MODEL}"
        self.current_query_plan = plan
        self.record_timing("llm_query_planning", step_started)
        return plan

    def apply_llm_concept_expansion(self, query: str, fallback_plan: dict[str, Any]) -> dict[str, Any]:
        content = self.call_ollama(
            [
                {
                    "role": "system",
                    "content": (
                        "You expand Steam game recommendation queries into reusable retrieval concepts. "
                        "Return strict JSON only. Do not recommend games."
                    ),
                },
                {"role": "user", "content": self.build_concept_expansion_prompt(query)},
            ],
            json_format=True,
            num_predict=180,
        )
        payload = json.loads(content)
        expanded_concepts = self.filter_concept_terms(
            self.parse_string_list(payload.get("expanded_concepts"), []),
        )
        avoid_concepts = self.filter_concept_terms(
            self.parse_string_list(payload.get("avoid_concepts"), []),
        )
        intent_axes = payload.get("intent_axes")
        expanded_concepts = expanded_concepts[:LLM_CONCEPT_EXPANSION_MAX_TERMS]

        plan = dict(fallback_plan)
        plan["search_query"] = " ".join([fallback_plan["search_query"]] + expanded_concepts).strip()
        plan["implied_domains"] = self.merge_title_suggestions(
            fallback_plan["implied_domains"],
            expanded_concepts[:8],
        )
        plan["implied_experiences"] = self.merge_title_suggestions(
            fallback_plan["implied_experiences"],
            expanded_concepts[8:],
        )
        plan["negative_terms"] = self.merge_title_suggestions(
            fallback_plan["negative_terms"],
            avoid_concepts,
        )
        plan["concept_expansion"] = {
            "expanded_concepts": expanded_concepts,
            "avoid_concepts": avoid_concepts,
            "intent_axes": intent_axes if isinstance(intent_axes, dict) else {},
        }
        return plan

    @staticmethod
    def build_concept_expansion_prompt(query: str) -> str:
        return (
            f"User request: {query}\n\n"
            "Return reusable Steam search concepts, not game titles. "
            "Use lowercase short phrases. Do not name games, franchises, studios, athletes, or brands. "
            "If the user rejects something, put it in avoid_concepts. "
            "For intent_axes, use exactly one value or 'any'. "
            "Valid values: pace slow/medium/fast/any; complexity low/medium/high/any; "
            "difficulty low/medium/high/mental/mechanical/any; social solo/cooperative/competitive/party/any; "
            "mood relaxing/tense/mysterious/funny/any; narrative low/medium/high/any. "
            "Return strict JSON only, like: "
            '{"expanded_concepts":["turn based tactics","complex systems"],'
            '"avoid_concepts":["fast reflexes"],'
            '"intent_axes":{"pace":"slow","complexity":"high","difficulty":"mental",'
            '"social":"solo","mood":"any","narrative":"any"}}'
        )

    @staticmethod
    def build_query_planning_prompt(query: str) -> str:
        return (
            "User request:\n"
            f"{query}\n\n"
            "Create a retrieval plan for a Steam game recommender. The search_query should contain "
            "descriptive genre, mechanics, theme, mood, and platform terms that help BM25 retrieval. "
            "If the user asks for something like a named game/franchise but not from the same franchise, "
            "put the named franchise/title terms in excluded_title_terms and describe the desired gameplay "
            "style in search_query. Keep excluded terms short lowercase title/franchise phrases. "
            "For popular sports requests, preserve canonical series and sport aliases in search_query: "
            "basketball should include NBA 2K, soccer/global football should include FIFA, EA SPORTS FC, "
            "eFootball, soccer, and football, and American football should include Madden and NFL. "
            "If the user only says football and does not mention NFL, Madden, or American football, treat it "
            "as soccer/global football. "
            "If the request combines vehicles/cars with football or soccer, treat it as vehicle soccer "
            "or arcade car football, not as regular FIFA/EA SPORTS FC football. Include Rocket League-style, "
            "vehicle soccer, cars, ball, driving, arcade sports, and multiplayer terms. "
            "If the request asks to manage a football/soccer club, coach, team, or season instead of directly "
            "playing matches, treat it as football management/sports management, not as FIFA/EA SPORTS FC action play. "
            "If the user says not too hard, easy, accessible, or casual, do not expand toward difficult/soulslike games. "
            "For vague mood/category requests, keep both the category and likely well-known examples in "
            "search_query when helpful: relaxing/cozy can include Stardew Valley, Unpacking, Dorfromantik, "
            "A Short Hike, and PowerWash Simulator; scary/horror can include Resident Evil, Outlast, "
            "Dead by Daylight, Phasmophobia, and Amnesia. "
            "If the request contains a famous person, athlete, team, fictional object, vehicle, movie, "
            "character, place, franchise, or cultural reference, infer the game-relevant meaning. "
            "For generic broad requests like 'most popular games' or 'best games' with no explicit "
            "genre, sport, franchise, person, object, theme, or mood, do not invent specific domains "
            "such as sports, basketball, horror, relaxing, cinematic, or action-adventure. Keep the "
            "plan general, leave suggested_title_terms empty, and rely on global popularity. "
            "Extract referenced_entities, implied_domains, implied_experiences, and candidate_families. "
            "For example, an athlete can imply a sport and career fantasy; an iconic vehicle can imply "
            "a franchise, driving, and action; a movie reference can imply licensed tie-ins or cinematic games. "
            "Also provide suggested_title_terms: likely Steam game title or franchise terms that should be "
            "looked up in the local database. These are retrieval hints, not final recommendations. "
            "Use general reasoning patterns, not one-off memorized fixes. The examples below are examples only; "
            "do not copy their entities or title terms unless the user's request actually mentions or implies them. "
            "Examples: Kobe Bryant -> basketball, "
            "NBA-style career, NBA 2K; Batmobile -> Batman, Arkham, LEGO Batman, superhero driving/action; "
            "John Wick -> stylish gun action, Max Payne, SUPERHOT; Harry Potter -> wizard school magic adventure. "
            "Return only JSON with this schema:\n"
            "{"
            '"search_query": "expanded retrieval text", '
            '"intent_type": "similar_to|popular_mainstream|mood|sport|licensed_or_cinematic|reference|constraint|general", '
            '"specificity": "specific|broad|vague", '
            '"needs_popularity": false, '
            '"needs_diversity": false, '
            '"referenced_entities": ["person, object, franchise, movie, team, or other cultural reference"], '
            '"implied_domains": ["game-relevant domain such as basketball, superhero, wizard fantasy"], '
            '"implied_experiences": ["what the user wants to feel or do"], '
            '"candidate_families": ["broad candidate family to retrieve"], '
            '"excluded_title_terms": ["franchise or title to exclude"], '
            '"positive_terms": ["important desired concepts"], '
            '"negative_terms": ["concepts to avoid"], '
            '"suggested_title_terms": ["likely title or franchise to look up"]'
            "}"
        )

    def parse_query_plan(self, content: str, fallback_plan: dict[str, Any], query: str) -> dict[str, Any]:
        payload = json.loads(content)
        search_query = str(payload.get("search_query") or "").strip()
        if not search_query:
            search_query = fallback_plan["search_query"]

        excluded_title_terms = payload.get("excluded_title_terms", [])
        if not isinstance(excluded_title_terms, list):
            excluded_title_terms = fallback_plan["excluded_title_terms"]

        positive_terms = payload.get("positive_terms", [])
        if not isinstance(positive_terms, list):
            positive_terms = fallback_plan["positive_terms"]

        negative_terms = payload.get("negative_terms", [])
        if not isinstance(negative_terms, list):
            negative_terms = fallback_plan["negative_terms"]

        suggested_title_terms = payload.get("suggested_title_terms", [])
        if not isinstance(suggested_title_terms, list):
            suggested_title_terms = fallback_plan["suggested_title_terms"]

        intent_type = str(payload.get("intent_type") or fallback_plan["intent_type"]).lower().strip()
        specificity = str(payload.get("specificity") or fallback_plan["specificity"]).lower().strip()
        needs_popularity = self.parse_bool(payload.get("needs_popularity"), fallback_plan["needs_popularity"])
        needs_diversity = self.parse_bool(payload.get("needs_diversity"), fallback_plan["needs_diversity"])
        referenced_entities = self.parse_string_list(payload.get("referenced_entities"), fallback_plan["referenced_entities"])
        implied_domains = self.parse_string_list(payload.get("implied_domains"), fallback_plan["implied_domains"])
        implied_experiences = self.parse_string_list(payload.get("implied_experiences"), fallback_plan["implied_experiences"])
        candidate_families = self.parse_string_list(payload.get("candidate_families"), fallback_plan["candidate_families"])
        fallback_suggestions = fallback_plan["suggested_title_terms"]
        if fallback_plan["referenced_entities"]:
            referenced_entities = self.merge_title_suggestions(
                fallback_plan["referenced_entities"],
                referenced_entities,
            )
            implied_domains = self.merge_title_suggestions(
                fallback_plan["implied_domains"],
                implied_domains,
            )
            implied_experiences = self.merge_title_suggestions(
                fallback_plan["implied_experiences"],
                implied_experiences,
            )
            candidate_families = self.merge_title_suggestions(
                fallback_plan["candidate_families"],
                candidate_families,
            )
        if self.is_generic_popularity_query(query):
            search_query = fallback_plan["search_query"]
            intent_type = "popular_mainstream"
            specificity = "broad"
            needs_popularity = True
            needs_diversity = fallback_plan["needs_diversity"]
            referenced_entities = fallback_plan["referenced_entities"]
            implied_domains = fallback_plan["implied_domains"]
            implied_experiences = fallback_plan["implied_experiences"]
            candidate_families = fallback_plan["candidate_families"]
            suggested_title_terms = fallback_plan["suggested_title_terms"]
        if self.should_preserve_fallback_sport_plan(query):
            search_query = fallback_plan["search_query"]
            intent_type = fallback_plan["intent_type"]
            implied_domains = fallback_plan["implied_domains"]
            candidate_families = fallback_plan["candidate_families"]
            suggested_title_terms = fallback_plan["suggested_title_terms"]
        valid_referenced_entities = [
            entity
            for entity in referenced_entities
            if self.reference_is_supported_by_query(entity, query)
        ]
        if referenced_entities and not valid_referenced_entities:
            referenced_entities = fallback_plan["referenced_entities"]
            implied_domains = fallback_plan["implied_domains"]
            implied_experiences = fallback_plan["implied_experiences"]
            candidate_families = fallback_plan["candidate_families"]
            suggested_title_terms = fallback_plan["suggested_title_terms"]
        else:
            referenced_entities = valid_referenced_entities
        if self.plan_conflicts_with_query(query, implied_domains, candidate_families):
            referenced_entities = fallback_plan["referenced_entities"]
            implied_domains = fallback_plan["implied_domains"]
            implied_experiences = fallback_plan["implied_experiences"]
            candidate_families = fallback_plan["candidate_families"]
            suggested_title_terms = fallback_plan["suggested_title_terms"]
        excluded_title_terms = self.filter_excluded_title_terms(
            excluded_title_terms,
            fallback_plan["excluded_title_terms"],
            query,
        )
        suggested_title_terms = self.merge_title_suggestions(
            suggested_title_terms,
            fallback_suggestions,
        )
        suggested_title_terms = self.filter_suggested_title_terms(
            suggested_title_terms,
            implied_domains,
            candidate_families,
            query,
        )

        search_query = self.enrich_search_query(
            search_query,
            referenced_entities,
            implied_domains,
            implied_experiences,
            candidate_families,
            suggested_title_terms,
        )

        return {
            "search_query": search_query,
            "original_query": query,
            "intent_type": intent_type or "general",
            "specificity": specificity or "vague",
            "needs_popularity": needs_popularity,
            "needs_diversity": needs_diversity,
            "referenced_entities": referenced_entities,
            "implied_domains": implied_domains,
            "implied_experiences": implied_experiences,
            "candidate_families": candidate_families,
            "excluded_title_terms": [str(term).lower() for term in excluded_title_terms if str(term).strip()],
            "positive_terms": [str(term).lower() for term in positive_terms if str(term).strip()],
            "negative_terms": [str(term).lower() for term in negative_terms if str(term).strip()],
            "suggested_title_terms": [
                str(term).lower()
                for term in suggested_title_terms
                if str(term).strip()
            ],
        }

    def fallback_query_plan(self, query: str) -> dict[str, Any]:
        referenced_entities = self.fallback_referenced_entities(query)
        implied_domains = self.fallback_implied_domains(query)
        implied_experiences = self.fallback_implied_experiences(query)
        candidate_families = self.fallback_candidate_families(query)
        suggested_title_terms = self.filter_suggested_title_terms(
            self.suggested_title_terms(query),
            implied_domains,
            candidate_families,
            query,
        )
        search_query = self.enrich_search_query(
            self.expand_query(query),
            referenced_entities,
            implied_domains,
            implied_experiences,
            candidate_families,
            suggested_title_terms,
        )
        return {
            "search_query": search_query,
            "original_query": query,
            "intent_type": self.fallback_intent_type(query),
            "specificity": self.fallback_specificity(query),
            "needs_popularity": self.fallback_needs_popularity(query),
            "needs_diversity": self.fallback_needs_diversity(query),
            "referenced_entities": referenced_entities,
            "implied_domains": implied_domains,
            "implied_experiences": implied_experiences,
            "candidate_families": candidate_families,
            "excluded_title_terms": self.excluded_title_terms(query),
            "positive_terms": [],
            "negative_terms": [],
            "suggested_title_terms": suggested_title_terms,
        }

    @staticmethod
    def parse_bool(value: Any, fallback: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes"}
        return fallback

    @staticmethod
    def parse_string_list(value: Any, fallback: list[str]) -> list[str]:
        if not isinstance(value, list):
            return fallback
        return [str(item).lower().strip() for item in value if str(item).strip()]

    @staticmethod
    def reference_is_supported_by_query(reference: str, query: str) -> bool:
        generic_references = {
            "game",
            "games",
            "movie",
            "movies",
            "film",
            "films",
            "sport",
            "sports",
        }
        if reference.strip().lower() in generic_references:
            return False
        reference_tokens = set(GameSearchEngine.tokenize(reference))
        query_tokens = set(GameSearchEngine.tokenize(query))
        if not reference_tokens:
            return False
        return reference_tokens <= query_tokens

    @classmethod
    def filter_excluded_title_terms(
        cls,
        excluded_title_terms: list[str],
        fallback_excluded_title_terms: list[str],
        query: str,
    ) -> list[str]:
        fallback_terms = {
            str(term).lower().strip()
            for term in fallback_excluded_title_terms
            if str(term).strip()
        }
        filtered = []
        for term in excluded_title_terms:
            normalized_term = str(term).lower().strip()
            if not normalized_term:
                continue
            if normalized_term in fallback_terms or cls.text_matches_term(query, normalized_term):
                filtered.append(normalized_term)
        return filtered

    @classmethod
    def should_preserve_fallback_sport_plan(cls, query: str) -> bool:
        query_tokens = set(cls.tokenize(query))
        if cls.is_vehicle_football_query_tokens(query_tokens):
            return False
        if "football" in query_tokens and not query_tokens & {"nfl", "madden", "american"}:
            return True
        return False

    @classmethod
    def should_use_llm_concept_expansion(cls, query: str, fallback_plan: dict[str, Any]) -> bool:
        if fallback_plan.get("suggested_title_terms"):
            return False
        if fallback_plan.get("referenced_entities"):
            return False
        if fallback_plan.get("intent_type") in {"sport", "popular_mainstream", "mood", "reference", "licensed_or_cinematic"}:
            return False
        query_tokens = set(cls.tokenize(query))
        if cls.detect_structured_intents(query_tokens):
            return False
        return len(query_tokens) >= 5

    @staticmethod
    def merge_title_suggestions(
        primary_suggestions: list[str],
        fallback_suggestions: list[str],
    ) -> list[str]:
        merged = []
        seen = set()
        for suggestion in list(primary_suggestions) + list(fallback_suggestions):
            normalized = str(suggestion).lower().strip()
            if not normalized or normalized in seen:
                continue
            merged.append(normalized)
            seen.add(normalized)
        return merged

    def filter_concept_terms(self, terms: list[str]) -> list[str]:
        filtered = []
        seen = set()
        for term in terms:
            normalized = self.loose_text(str(term))
            if not normalized or normalized in seen:
                continue
            if "|" in str(term):
                continue
            if len(normalized) > 60 or len(normalized.split()) > 6:
                continue
            if self.concept_term_looks_like_title(normalized):
                continue
            filtered.append(normalized)
            seen.add(normalized)
            if len(filtered) >= LLM_CONCEPT_EXPANSION_MAX_TERMS:
                break
        return filtered

    def concept_term_looks_like_title(self, term: str) -> bool:
        known_title_terms = {
            "elden ring",
            "dark souls",
            "sekiro",
            "hollow knight",
            "hades",
            "celeste",
            "cuphead",
            "dead cells",
            "stardew valley",
            "factorio",
            "civilization",
            "xcom",
            "max payne",
            "superhot",
            "nba 2k",
            "fifa",
            "ea sports fc",
            "madden",
        }
        if term in known_title_terms:
            return True
        for marker, family in FRANCHISE_MARKERS:
            if term in {self.loose_text(marker), self.loose_text(family)}:
                return True
        return any(self.loose_text(record.name) == term for record in self.records)

    @staticmethod
    def intent_axis_concepts(intent_axes: dict[str, Any]) -> list[str]:
        concepts = []
        allowed_values = {
            "pace": {"slow", "medium", "fast"},
            "complexity": {"low", "medium", "high"},
            "difficulty": {"low", "medium", "high", "mental", "mechanical"},
            "social": {"solo", "cooperative", "competitive", "party"},
            "mood": {"relaxing", "tense", "mysterious", "funny"},
            "narrative": {"low", "medium", "high"},
        }
        for axis, value in intent_axes.items():
            axis_text = str(axis).lower().strip()
            value_text = str(value).lower().strip()
            if "|" in value_text:
                continue
            if axis_text not in allowed_values or value_text not in allowed_values[axis_text]:
                continue
            concepts.append(f"{value_text} {axis_text}")
        return concepts

    @staticmethod
    def plan_conflicts_with_query(
        query: str,
        implied_domains: list[str],
        candidate_families: list[str],
    ) -> bool:
        query_tokens = set(GameSearchEngine.tokenize(query))
        context = " ".join(implied_domains + candidate_families).lower()
        if query_tokens & {"movie", "movies", "film", "films"}:
            return not any(term in context for term in ["movie", "film", "cinematic", "licensed", "tie-in"])
        return False

    @staticmethod
    def enrich_search_query(
        search_query: str,
        referenced_entities: list[str],
        implied_domains: list[str],
        implied_experiences: list[str],
        candidate_families: list[str],
        suggested_title_terms: list[str],
    ) -> str:
        additions = (
            referenced_entities
            + implied_domains
            + implied_experiences
            + candidate_families
            + [str(term).lower().strip() for term in suggested_title_terms if str(term).strip()]
        )
        return " ".join([search_query] + additions).strip()

    @staticmethod
    def filter_suggested_title_terms(
        suggested_title_terms: list[str],
        implied_domains: list[str],
        candidate_families: list[str],
        query: str,
    ) -> list[str]:
        context = " ".join(implied_domains + candidate_families + [query]).lower()
        title_domains = {
            "nba": "basketball",
            "nba 2k": "basketball",
            "fifa": "soccer",
            "ea sports fc": "soccer",
            "efootball": "soccer",
            "madden": "american_football",
            "madden nfl": "american_football",
            "nfl": "american_football",
            "f1": "racing",
        }
        requested_domains = set()
        if "basketball" in context or "nba" in context:
            requested_domains.add("basketball")
        if "soccer" in context or "global football" in context or "football (soccer)" in context:
            requested_domains.add("soccer")
        if "american football" in context or "nfl" in context:
            requested_domains.add("american_football")
        if "racing" in context or "formula" in context or "f1" in context:
            requested_domains.add("racing")

        broad_sports = "sports" in context and not requested_domains
        filtered = []
        for term in suggested_title_terms:
            normalized_term = str(term).lower().strip()
            term_domain = title_domains.get(normalized_term)
            if term_domain and requested_domains and term_domain not in requested_domains and not broad_sports:
                continue
            filtered.append(normalized_term)
        return filtered

    @staticmethod
    def expand_query(query: str) -> str:
        expanded = query
        query_tokens = set(GameSearchEngine.tokenize(query))
        normalized = query.lower()
        if "call of duty" in normalized:
            expanded += (
                " first person shooter fps military modern warfare tactical multiplayer "
                "online pvp gunplay action shooter team-based combat"
            )
        if GameSearchEngine.is_vehicle_football_query_tokens(query_tokens):
            expanded += (
                " vehicle soccer car soccer car football rocket league style "
                "arcade driving sports cars ball goal arena multiplayer pvp"
            )
        if GameSearchEngine.is_football_management_query_tokens(query_tokens):
            expanded += (
                " football manager soccer management club management sports management "
                "tactics transfers squad season coach simulation strategy"
            )
        for sport in GameSearchEngine.detect_sport_intents(query_tokens):
            expanded += str(SPORT_INTENTS[sport]["expansion"])
        for category in GameSearchEngine.detect_category_intents(query_tokens):
            expanded += str(CATEGORY_INTENTS[category]["expansion"])
        return expanded

    @staticmethod
    def excluded_title_terms(query: str) -> list[str]:
        normalized = query.lower()
        excluded = []
        excludes_named_title = (
            "not from the same franchise" in normalized
            or "not the same franchise" in normalized
            or "but not call of duty" in normalized
            or "not call of duty" in normalized
        )
        if excludes_named_title:
            if "call of duty" in normalized:
                excluded.extend(["call of duty", "call of duty®"])
        return excluded

    @staticmethod
    def suggested_title_terms(query: str) -> list[str]:
        query_tokens = set(GameSearchEngine.tokenize(query))
        normalized = query.lower()
        suggestions: list[str] = []

        if "call of duty" in normalized:
            suggestions.extend([
                "battlefield",
                "insurgency",
                "arma",
                "squad",
                "hell let loose",
                "counter-strike",
                "world war 3",
            ])
        if "kobe bryant" in normalized:
            suggestions.extend(["nba 2k", "nba", "basketball"])
        if "batmobile" in normalized:
            suggestions.extend(["batman", "arkham", "lego batman", "mad max"])
        if "john wick" in normalized:
            suggestions.extend(["max payne", "superhot", "midnight fight express"])
        if "harry potter" in normalized:
            suggestions.extend(["hogwarts", "lego harry potter", "magic"])
        if "movie" in normalized or "film" in normalized:
            suggestions.extend(["late shift", "the complex", "uncharted", "lego", "jurassic", "star wars"])
        if GameSearchEngine.is_vehicle_football_query_tokens(query_tokens):
            suggestions.extend(["rocket league", "soccar", "car soccer", "vehicle soccer"])
        if GameSearchEngine.is_football_management_query_tokens(query_tokens):
            suggestions.extend(["football manager", "we are football", "new star manager"])

        for sport in GameSearchEngine.detect_sport_intents(query_tokens):
            suggestions.extend(SPORT_INTENTS[sport].get("canonical_title_terms", set()))

        for category in GameSearchEngine.detect_category_intents(query_tokens):
            suggestions.extend(CATEGORY_INTENTS[category].get("canonical_title_terms", set()))

        deduped = []
        seen = set()
        for suggestion in suggestions:
            normalized_suggestion = str(suggestion).lower().strip()
            if not normalized_suggestion or normalized_suggestion in seen:
                continue
            deduped.append(normalized_suggestion)
            seen.add(normalized_suggestion)
        return deduped

    @staticmethod
    def fallback_intent_type(query: str) -> str:
        normalized = query.lower()
        query_tokens = set(GameSearchEngine.tokenize(query))
        if GameSearchEngine.is_vehicle_football_query_tokens(query_tokens):
            return "sport"
        if GameSearchEngine.is_football_management_query_tokens(query_tokens):
            return "sport"
        if "like" in query_tokens or "similar" in query_tokens:
            return "similar_to"
        if GameSearchEngine.detect_sport_intents(query_tokens):
            return "sport"
        if "movie" in query_tokens or "film" in query_tokens:
            return "licensed_or_cinematic"
        if GameSearchEngine.fallback_referenced_entities(query):
            return "reference"
        if GameSearchEngine.detect_category_intents(query_tokens):
            return "mood"
        if GameSearchEngine.fallback_needs_popularity(query):
            return "popular_mainstream"
        return "general"

    @staticmethod
    def fallback_specificity(query: str) -> str:
        tokens = GameSearchEngine.tokenize(query)
        if len(tokens) <= 4:
            return "broad"
        if GameSearchEngine.fallback_referenced_entities(query):
            return "specific"
        return "vague"

    @staticmethod
    def fallback_needs_popularity(query: str) -> bool:
        tokens = set(GameSearchEngine.tokenize(query))
        return bool(tokens & {"popular", "famous", "mainstream", "known", "know", "best", "played"})

    @classmethod
    def is_generic_popularity_query(cls, query: str) -> bool:
        tokens = set(cls.tokenize(query))
        if not tokens:
            return False
        popularity_terms = {"popular", "famous", "mainstream", "known", "know", "best", "played", "top"}
        generic_game_terms = {"game", "games", "steam", "pc"}
        if not tokens & popularity_terms:
            return False
        if tokens - popularity_terms - generic_game_terms - {"the", "most", "what", "are", "is", "me", "give", "show"}:
            return False
        return bool(tokens & generic_game_terms)

    @staticmethod
    def fallback_needs_diversity(query: str) -> bool:
        tokens = set(GameSearchEngine.tokenize(query))
        return bool(tokens & {"sports", "sport", "movie", "movies", "games"}) and not bool(
            tokens & {"basketball", "football", "soccer", "nba", "nfl"}
        )

    @staticmethod
    def fallback_referenced_entities(query: str) -> list[str]:
        normalized = query.lower()
        references = []
        reference_patterns = {
            "kobe bryant": "kobe bryant",
            "batmobile": "batmobile",
            "john wick": "john wick",
            "harry potter": "harry potter",
            "lord of the rings": "lord of the rings",
            "call of duty": "call of duty",
        }
        for pattern, reference in reference_patterns.items():
            if pattern in normalized:
                references.append(reference)
        return references

    @staticmethod
    def fallback_implied_domains(query: str) -> list[str]:
        normalized = query.lower()
        query_tokens = set(GameSearchEngine.tokenize(query))
        domains = []
        if GameSearchEngine.is_vehicle_football_query_tokens(query_tokens):
            domains.extend(["vehicle soccer", "arcade sports", "car football", "driving sports"])
        if GameSearchEngine.is_football_management_query_tokens(query_tokens):
            domains.extend(["football management", "sports management", "club management", "soccer tactics"])
        if "kobe bryant" in normalized:
            domains.extend(["basketball", "nba", "professional basketball"])
        if "batmobile" in normalized:
            domains.extend(["batman", "superhero", "driving", "vehicle action"])
        if "john wick" in normalized:
            domains.extend(["stylish gun action", "third person shooter", "cinematic action"])
        if "harry potter" in normalized:
            domains.extend(["wizard fantasy", "magic school", "adventure"])
        if "movie" in normalized or "film" in normalized:
            domains.extend(["movie tie-in", "cinematic adventure", "interactive movie"])
        return domains

    @staticmethod
    def fallback_implied_experiences(query: str) -> list[str]:
        normalized = query.lower()
        query_tokens = set(GameSearchEngine.tokenize(query))
        experiences = []
        if GameSearchEngine.is_vehicle_football_query_tokens(query_tokens):
            experiences.extend(["score goals with cars", "drive cars into a ball", "arcade vehicle competition"])
        if GameSearchEngine.is_football_management_query_tokens(query_tokens):
            experiences.extend(["manage a football club", "set tactics and transfers", "coach a team season"])
        if "kobe bryant" in normalized:
            experiences.extend(["play like a basketball star", "score points", "basketball career mode"])
        if "batmobile" in normalized:
            experiences.extend(["drive an iconic vehicle", "superhero action driving"])
        if "john wick" in normalized:
            experiences.extend(["stylish precise gun combat", "cinematic action hero"])
        if "harry potter" in normalized:
            experiences.extend(["cast spells", "explore a wizard school"])
        return experiences

    @staticmethod
    def fallback_candidate_families(query: str) -> list[str]:
        normalized = query.lower()
        query_tokens = set(GameSearchEngine.tokenize(query))
        families = []
        if GameSearchEngine.is_vehicle_football_query_tokens(query_tokens):
            families.extend(["rocket league style games", "vehicle soccer games", "arcade car sports games"])
        if GameSearchEngine.is_football_management_query_tokens(query_tokens):
            families.extend(["football management games", "soccer club management games", "sports strategy simulations"])
        if "kobe bryant" in normalized:
            families.extend(["nba basketball simulation", "basketball career games"])
        if "batmobile" in normalized:
            families.extend(["batman games", "superhero vehicle action", "open world driving action"])
        if "movie" in normalized or "film" in normalized:
            families.extend(["interactive movie games", "licensed movie tie-in games", "cinematic adventure games"])
        if "john wick" in normalized:
            families.extend(["stylish gun action games", "cinematic shooter games"])
        if "harry potter" in normalized:
            families.extend(["wizard fantasy games", "licensed fantasy adventure games"])
        return families

    @staticmethod
    def record_matches_excluded_terms(record: GameRecord, excluded_terms: list[str]) -> bool:
        if not excluded_terms:
            return False
        name = record.name.lower()
        return any(term in name for term in excluded_terms)

    def rank_candidates(
        self, query: str, candidates: list[GameRecord]
    ) -> list[tuple[GameRecord, float]]:
        """
        Rank candidates with a weighted, explainable relevance score.

        BM25 is still the main signal, but metadata overlap and player
        reception help push better matches toward the top.
        """
        max_bm25 = max(
            (self.current_scores.get(record.app_id, 0.0) for record in candidates),
            default=0.0,
        )
        ranked = [
            (record, self.combined_score(query, record, max_bm25))
            for record in candidates
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        if ENABLE_LLM_RERANK and self.strategy_enabled("use_llm_rerank"):
            return self.rerank_with_llm(query, ranked)
        self.last_ranking_mode = "deterministic"
        return ranked[:DEFAULT_MATCH_COUNT]

    def rerank_with_llm(
        self,
        query: str,
        ranked_candidates: list[tuple[GameRecord, float]],
    ) -> list[tuple[GameRecord, float]]:
        rerank_pool = ranked_candidates[:LLM_RERANK_CANDIDATE_COUNT]
        if not rerank_pool:
            self.last_ranking_mode = "deterministic-empty"
            return ranked_candidates[:DEFAULT_MATCH_COUNT]

        prompt = self.build_rerank_prompt(query, rerank_pool)
        step_started = time.perf_counter()
        try:
            content = self.call_ollama(
                [
                    {
                        "role": "system",
                        "content": (
                            "You rerank Steam game candidates. Use only the provided candidates. "
                            "Return strict JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                json_format=True,
                num_predict=220,
            )
            try:
                ordered_ids = self.parse_rerank_ids(content)
                repaired = False
            except Exception:
                ordered_ids = self.repair_rerank_json(query, prompt, content)
                repaired = True
        except Exception as exc:
            self.last_ranking_mode = f"deterministic-fallback: {type(exc).__name__}"
            self.record_timing("llm_rerank", step_started)
            return ranked_candidates[:DEFAULT_MATCH_COUNT]

        candidate_by_id = {record.app_id: (record, score) for record, score in rerank_pool}
        reranked: list[tuple[GameRecord, float]] = []
        for app_id in ordered_ids:
            if app_id in candidate_by_id and candidate_by_id[app_id] not in reranked:
                reranked.append(candidate_by_id[app_id])

        for candidate in rerank_pool:
            if candidate not in reranked:
                reranked.append(candidate)

        self.last_ranking_mode = f"llm:{OLLAMA_MODEL}" + ("+json-repair" if repaired else "")
        self.record_timing("llm_rerank", step_started)
        return reranked[:DEFAULT_MATCH_COUNT]

    def repair_rerank_json(self, query: str, original_prompt: str, bad_content: str) -> list[str]:
        content = self.call_ollama(
            [
                {
                    "role": "system",
                    "content": (
                        "Repair invalid JSON for a Steam game reranker. "
                        "Return strict JSON only. Do not explain."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "The previous reranker response was invalid JSON or did not match the schema.\n\n"
                        f"User request:\n{query}\n\n"
                        "Original reranking task and candidates:\n"
                        f"{original_prompt}\n\n"
                        "Invalid response:\n"
                        f"{bad_content}\n\n"
                        'Return only valid JSON like {"ranked_app_ids":["123","456","789","101","112"],"reason":"brief"} '
                        "using only app_id values listed in the candidates."
                    ),
                },
            ],
            json_format=True,
            num_predict=180,
        )
        return self.parse_rerank_ids(content)

    @classmethod
    def family_key(cls, record: GameRecord) -> str:
        name = cls.loose_text(record.name)
        padded_name = f" {name} "
        for marker, family in FRANCHISE_MARKERS:
            loose_marker = cls.loose_text(marker)
            if loose_marker and (f" {loose_marker} " in padded_name or loose_marker in name):
                return family
        normalized = re.sub(r"\b(19|20)\d{2}\b", " ", name)
        normalized = re.sub(r"\b(edition|remastered|remake|goty|deluxe|ultimate|standard|collection)\b", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized or record.app_id

    @staticmethod
    def release_year(record: GameRecord) -> int:
        release_date = str(record.raw.get("release_date") or "")
        match = re.search(r"(19|20)\d{2}", release_date)
        if match:
            return int(match.group(0))
        match = re.search(r"(19|20)\d{2}", record.name)
        if match:
            return int(match.group(0))
        return 0

    def build_rerank_prompt(
        self,
        query: str,
        candidates: list[tuple[GameRecord, float]],
    ) -> str:
        candidate_blocks = []
        for index, (record, score) in enumerate(candidates, start=1):
            tags = ", ".join(record._normalize_tags(record.raw.get("tags"))[:8]) or "unknown"
            genres = ", ".join(record.raw.get("genres", [])[:5]) or "unknown"
            review_text = self.review_documents.get(record.app_id, "")
            review_excerpt = review_text[:700] if review_text else "none"
            route_evidence = self.route_evidence_text(record.app_id)
            family = self.family_key(record)
            release_year = self.release_year(record)
            yearly_family = family in YEARLY_FRANCHISE_FAMILIES
            candidate_blocks.append(
                "\n".join(
                    [
                        f"{index}. app_id: {record.app_id}",
                        f"name: {record.name}",
                        f"deterministic_score: {score:.4f}",
                        f"series_family: {family}",
                        f"is_yearly_or_seasonal_franchise: {str(yearly_family).lower()}",
                        f"release_date: {record.raw.get('release_date') or 'unknown'}",
                        f"release_year: {release_year or 'unknown'}",
                        f"route_evidence: {route_evidence}",
                        f"genres: {genres}",
                        f"tags: {tags}",
                        f"description: {record.short_description}",
                        f"review_excerpt: {review_excerpt}",
                    ]
                )
            )

        return (
            "User request:\n"
            f"{query}\n\n"
            "Candidates:\n"
            f"{'\n\n'.join(candidate_blocks)}\n\n"
            "Choose the 5 best app_id values for the user. Prefer exact intent match over popularity. "
            "For yearly or seasonal franchises such as NBA 2K, Madden NFL, EA SPORTS FC/FIFA, F1, "
            "and Football Manager, prefer the latest release_year among candidates in the same series_family. "
            "After choosing the latest yearly representative, fill remaining slots only with games that genuinely "
            "match the user's requested sport, genre, theme, or experience. Do not include weak incidental matches "
            "such as pinball, parody, management, or unrelated games unless the user asked for that subtype. "
            "If multiple candidates are from the same yearly franchise family, include only the latest release_year "
            "from that family unless the user explicitly asks to compare versions. Do not include both NBA 2K25 "
            "and NBA 2K26, both Madden NFL 25 and Madden NFL 26, or both EA SPORTS FC 25 and EA SPORTS FC 26 "
            "in the same top 5 for a general recommendation. "
            "Avoid adult, sexual, or fetish games unless the user clearly asks for that content. "
            "For non-yearly theme/franchise families, prefer the strongest fit or best candidate rather than "
            "automatically choosing the newest. "
            "Use route_evidence as retrieval support: multiple routes means the candidate was found by "
            "independent signals; llm_title_suggestion means a planner-suggested title matched the local database; "
            "popularity_category means it matched a popularity-aware category route. "
            "Use reviews only as supporting evidence. Do not include any app_id not listed above. "
            "Return only JSON with this schema:\n"
            '{"ranked_app_ids": ["123", "456"], "reason": "brief"}'
        )

    @staticmethod
    def parse_rerank_ids(content: str) -> list[str]:
        payload = json.loads(content)
        ranked_app_ids = payload.get("ranked_app_ids")
        if not isinstance(ranked_app_ids, list):
            raise ValueError("LLM reranker did not return ranked_app_ids")
        return [str(app_id) for app_id in ranked_app_ids]

    def generate_answer(self, query: str, matches: list[tuple[GameRecord, float]]) -> str:
        """
        Generate a grounded recommendation answer from ranked metadata.
        """
        if not matches:
            self.last_generation_mode = "empty"
            return "No games were available to recommend."

        if not ENABLE_LLM_ANSWER:
            self.last_generation_mode = "deterministic-disabled"
            return self.generate_fallback_answer(query, matches)

        prompt = self.build_recommendation_prompt(query, matches)
        try:
            content = self.call_ollama(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are a careful Steam game recommender. Use only the candidate games "
                            "provided by the application. Do not invent games, prices, tags, or facts."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                num_predict=320,
            )
        except Exception as exc:
            self.last_generation_mode = f"fallback: {type(exc).__name__}"
            return self.generate_fallback_answer(query, matches)

        if not content:
            self.last_generation_mode = "fallback: empty-ollama-response"
            return self.generate_fallback_answer(query, matches)

        self.last_generation_mode = f"ollama:{OLLAMA_MODEL}"
        return content

    def call_ollama(
        self,
        messages: list[dict[str, str]],
        *,
        json_format: bool = False,
        num_predict: int = 320,
    ) -> str:
        response = self.ollama_client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            think=False,
            format="json" if json_format else None,
            options={
                "temperature": OLLAMA_TEMPERATURE,
                "top_p": 0.9,
                "num_predict": num_predict,
            },
        )
        return response.message.content.strip()

    def build_recommendation_prompt(
        self, query: str, matches: list[tuple[GameRecord, float]]
    ) -> str:
        candidate_blocks = []
        for index, (record, score) in enumerate(matches, start=1):
            tags = ", ".join(record._normalize_tags(record.raw.get("tags"))[:8]) or "unknown"
            genres = ", ".join(record.raw.get("genres", [])[:5]) or "unknown"
            platforms = ", ".join(
                platform
                for platform in ("windows", "mac", "linux")
                if record.raw.get(platform)
            ) or "unknown"
            price = record.raw.get("price")
            price_text = "free" if price == 0 else f"${price}" if price is not None else "unknown"
            route_evidence = self.route_evidence_text(record.app_id)
            profile = record.game_profile
            profile_evidence = "none available"
            if profile:
                profile_evidence = "; ".join(
                    part
                    for part in [
                        f"core experience: {profile.get('core_experience')}" if profile.get("core_experience") else "",
                        f"difficulty: {profile.get('difficulty')}" if profile.get("difficulty") else "",
                        f"reflex demand: {profile.get('reflex_demand')}" if profile.get("reflex_demand") else "",
                        f"strategic depth: {profile.get('strategic_depth')}" if profile.get("strategic_depth") else "",
                        f"complexity: {profile.get('complexity')}" if profile.get("complexity") else "",
                        f"narrative focus: {profile.get('narrative_focus')}" if profile.get("narrative_focus") else "",
                        f"players liked: {', '.join(profile.get('what_players_liked') or [])}"
                        if profile.get("what_players_liked")
                        else "",
                        f"players disliked: {', '.join(profile.get('what_players_disliked') or [])}"
                        if profile.get("what_players_disliked")
                        else "",
                    ]
                    if part
                ) or "none available"
            candidate_blocks.append(
                "\n".join(
                    [
                        f"{index}. {record.name}",
                        f"Score: {score:.4f}",
                        f"Route evidence: {route_evidence}",
                        f"Genres: {genres}",
                        f"Tags: {tags}",
                        f"Price: {price_text}",
                        f"Release date: {record.raw.get('release_date') or 'unknown'}",
                        f"Platforms: {platforms}",
                        f"Description: {record.short_description or 'No short description available.'}",
                        f"Offline profile evidence: {profile_evidence}",
                        f"Selected positive review snippets: {self.format_review_snippets(record.app_id)}",
                    ]
                )
            )

        return (
            "User request:\n"
            f"{query}\n\n"
            "Candidate games retrieved from the Steam database:\n"
            f"{'\n\n'.join(candidate_blocks)}\n\n"
            "Write a concise recommendation answer. Start with the best overall match, then mention "
            "the other good options. For each recommendation, explain the fit using the provided "
            "route evidence, genres, tags, price, platforms, description, offline profile evidence, or review snippets. "
            "If profile evidence is available, use it for difficulty, complexity, reflex demand, strategic depth, "
            "narrative focus, and what players liked or disliked. If a candidate is only a partial fit, "
            "say that plainly. Do not recommend games outside this candidate list."
        )

    def generate_fallback_answer(
        self, query: str, matches: list[tuple[GameRecord, float]]
    ) -> str:
        best_record, _ = matches[0]
        lines = [
            f'For "{query}", the strongest match is {best_record.name}.',
            "Based on the retrieved Steam metadata, the best options are:",
        ]

        for record, score in matches:
            tags = ", ".join(record._normalize_tags(record.raw.get("tags"))[:4])
            genres = ", ".join(record.raw.get("genres", [])[:3])
            review_evidence = self.format_review_snippets(record.app_id, max_reviews=1)
            evidence = review_evidence or tags or genres or record.short_description
            routes = self.route_evidence_text(record.app_id)
            lines.append(f"- {record.name}: score {score:.2f}. Routes: {routes}. Relevant signals: {evidence}.")

        if self.last_generation_mode == "deterministic-disabled":
            lines.append(
                "This answer used the deterministic fallback because LLM answer generation is disabled."
            )
        else:
            lines.append(
                "This answer used the deterministic fallback because the local Ollama model was unavailable or returned no text."
            )
        return "\n".join(lines)

    def route_evidence_text(self, app_id: str) -> str:
        routes = self.current_candidate_routes.get(app_id, [])
        if not routes:
            return "none recorded"

        labels = {
            "text": "text retrieval",
            "embedding": "semantic embedding retrieval",
            "llm_title_suggestion": "LLM title suggestion matched local DB",
            "structured_intent": "structured intent match",
            "popularity_category": "popularity/category match",
            "global_popularity": "global popularity match",
        }
        return ", ".join(labels.get(route, route) for route in routes)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def format_review_snippets(self, app_id: str, max_reviews: int | None = None) -> str:
        reviews = self.current_reviews.get(app_id, [])
        if max_reviews is not None:
            reviews = reviews[:max_reviews]
        snippets = []
        for review in reviews:
            cleaned = GameRecord._clean_text(review.get("review", ""))
            if not cleaned:
                continue
            if len(cleaned) > MAX_REVIEW_SNIPPET_CHARS:
                cleaned = cleaned[:MAX_REVIEW_SNIPPET_CHARS].rsplit(" ", 1)[0] + "..."
            label = "positive" if review.get("voted_up") else "negative"
            snippets.append(f"{label}: {cleaned}")
        return " | ".join(snippets) if snippets else "none available"

    def combined_score(self, query: str, record: GameRecord, max_bm25: float) -> float:
        query_tokens = set(self.tokenize(query)) | self.current_intent_tokens
        bm25_score = self.current_scores.get(record.app_id, 0.0)
        normalized_bm25 = bm25_score / max_bm25 if max_bm25 > 0 else 0.0
        if self.is_generic_popularity_query(query):
            global_route_bonus = 0.08 if "global_popularity" in self.current_candidate_routes.get(record.app_id, []) else 0.0
            return (
                0.58 * self.raw_popularity_score(record)
                + 0.27 * self.quality_score(record)
                + 0.10 * normalized_bm25
                + global_route_bonus
            )

        tag_overlap = self.metadata_overlap(query_tokens, record._normalize_tags(record.raw.get("tags")))
        genre_overlap = self.metadata_overlap(query_tokens, record.raw.get("genres", []))
        category_overlap = self.metadata_overlap(query_tokens, record.raw.get("categories", []))
        quality = self.quality_score(record)
        popularity = self.popularity_score(record)
        constraint_bonus = self.constraint_bonus(query_tokens, record)

        score = (
            0.50 * normalized_bm25
            + 0.18 * tag_overlap
            + 0.10 * genre_overlap
            + 0.05 * category_overlap
            + 0.05 * quality
            + 0.04 * popularity
            + 0.08 * constraint_bonus
        )
        if self.requests_popular(query_tokens):
            score += 0.12 * popularity
        score += self.structured_intent_bonus(query_tokens, record)
        score += self.route_agreement_bonus(record.app_id)
        score -= self.weak_filler_penalty(query_tokens, record)
        score -= self.negative_preference_penalty(query_tokens, record)
        if "free" in query_tokens and record.raw.get("price") != 0:
            score *= 0.85
        return score

    def weak_filler_penalty(self, query_tokens: set[str], record: GameRecord) -> float:
        penalty = 0.0
        routes = set(self.current_candidate_routes.get(record.app_id, []))
        has_structured_query = bool(self.detect_structured_intents(query_tokens))
        if has_structured_query and routes == {"text"}:
            tag_overlap = self.metadata_overlap(query_tokens, record._normalize_tags(record.raw.get("tags")))
            genre_overlap = self.metadata_overlap(query_tokens, record.raw.get("genres", []))
            category_overlap = self.metadata_overlap(query_tokens, record.raw.get("categories", []))
            if max(tag_overlap, genre_overlap, category_overlap) < 0.12:
                penalty += 0.12

        if self.query_is_non_adult_context(query_tokens) and self.record_looks_adult(record):
            penalty += 0.28
        return penalty

    @classmethod
    def negative_preference_penalty(cls, query_tokens: set[str], record: GameRecord) -> float:
        wants_less_combat = bool(query_tokens & {"without", "less", "little", "low", "avoid", "no"}) and bool(
            query_tokens & {"combat", "fighting", "violent", "violence"}
        )
        if not wants_less_combat:
            return 0.0

        record_tokens = set(cls.tokenize(record.name))
        for tag in record._normalize_tags(record.raw.get("tags")):
            record_tokens.update(cls.tokenize(tag))
        for genre in record.raw.get("genres", []):
            record_tokens.update(cls.tokenize(str(genre)))
        for category in record.raw.get("categories", []):
            record_tokens.update(cls.tokenize(str(category)))

        combat_terms = {"action", "combat", "fighting", "shooter", "fps", "violent", "violence", "war"}
        return 0.10 if record_tokens & combat_terms else 0.0

    @staticmethod
    def query_is_non_adult_context(query_tokens: set[str]) -> bool:
        adult_terms = {"adult", "sexual", "sex", "hentai", "nsfw", "erotic", "fetish", "nude", "nudity"}
        return not bool(query_tokens & adult_terms)

    @classmethod
    def record_looks_adult(cls, record: GameRecord) -> bool:
        adult_terms = {
            "adult",
            "sexual",
            "sex",
            "hentai",
            "nsfw",
            "erotic",
            "fetish",
            "nudity",
            "mature",
        }
        name_tokens = set(cls.tokenize(record.name))
        tag_tokens: set[str] = set()
        for tag in record._normalize_tags(record.raw.get("tags")):
            tag_tokens.update(cls.tokenize(tag))
        category_tokens: set[str] = set()
        for category in record.raw.get("categories", []):
            category_tokens.update(cls.tokenize(str(category)))
        return bool((name_tokens | tag_tokens | category_tokens) & adult_terms)

    def route_agreement_bonus(self, app_id: str) -> float:
        routes = set(self.current_candidate_routes.get(app_id, []))
        bonus = 0.0
        if len(routes) >= 2:
            bonus += 0.04
        if "embedding" in routes:
            bonus += 0.025
        if "popularity_category" in routes:
            bonus += 0.03
        if "global_popularity" in routes:
            bonus += 0.03
        if "structured_intent" in routes:
            bonus += 0.02
        if "llm_title_suggestion" in routes:
            bonus += 0.04
        return bonus

    def metadata_overlap(self, query_tokens: set[str], labels: Any) -> float:
        if not query_tokens or not isinstance(labels, list):
            return 0.0

        label_tokens: set[str] = set()
        for label in labels:
            label_tokens.update(self.tokenize(str(label)))

        if not label_tokens:
            return 0.0

        overlap = query_tokens & label_tokens
        return len(overlap) / min(len(query_tokens), len(label_tokens))

    @staticmethod
    def quality_score(record: GameRecord) -> float:
        positive = int(record.raw.get("positive") or 0)
        negative = int(record.raw.get("negative") or 0)
        recommendations = int(record.raw.get("recommendations") or 0)
        stats = record.raw.get("review_stats") or {}
        global_reviews = int(stats.get("global_review_count") or positive + negative)
        sampled_reviews = int(stats.get("review_count") or 0)

        rating = float(stats.get("positive_ratio") or (positive / global_reviews if global_reviews else 0.5))
        recent_rating = float(stats.get("recent_positive_ratio") or 0.0)
        refund_ratio = float(stats.get("refund_ratio") or 0.0)
        confidence = min(math.log10(max(global_reviews, sampled_reviews) + 1) / 5, 1.0)
        popularity = min(math.log10(recommendations + 1) / 6, 1.0)

        score = 0.55 * (rating * confidence) + 0.20 * (recent_rating * confidence) + 0.25 * popularity
        return max(0.0, score - 0.15 * refund_ratio)

    @staticmethod
    def popularity_score(record: GameRecord) -> float:
        recommendations = int(record.raw.get("recommendations") or 0)
        positive = int(record.raw.get("positive") or 0)
        negative = int(record.raw.get("negative") or 0)
        stats = record.raw.get("review_stats") or {}
        sampled_reviews = int(stats.get("review_count") or 0)
        total_reviews = int(stats.get("global_review_count") or positive + negative)
        votes_up_total = int(stats.get("votes_up_total") or 0)
        recent_review_count = int(stats.get("recent_review_count") or 0)
        return max(
            min(math.log10(recommendations + 1) / 6, 1.0),
            min(math.log10(total_reviews + 1) / 6, 1.0),
            min(math.log10(sampled_reviews + 1) / 5, 1.0),
            min(math.log10(votes_up_total + 1) / 6, 1.0),
            min(math.log10(recent_review_count + 1) / 5, 1.0),
        )

    @staticmethod
    def raw_popularity_count(record: GameRecord) -> int:
        recommendations = int(record.raw.get("recommendations") or 0)
        positive = int(record.raw.get("positive") or 0)
        negative = int(record.raw.get("negative") or 0)
        stats = record.raw.get("review_stats") or {}
        total_reviews = int(stats.get("global_review_count") or positive + negative)
        sampled_reviews = int(stats.get("review_count") or 0)
        votes_up_total = int(stats.get("votes_up_total") or 0)
        recent_review_count = int(stats.get("recent_review_count") or 0)
        return max(recommendations, total_reviews, sampled_reviews, votes_up_total, recent_review_count)

    @staticmethod
    def raw_popularity_score(record: GameRecord) -> float:
        return min(math.log10(GameSearchEngine.raw_popularity_count(record) + 1) / 6, 1.0)

    @staticmethod
    def requests_popular(query_tokens: set[str]) -> bool:
        return bool(query_tokens & {"popular", "famous", "mainstream", "known", "know", "big", "aaa", "best", "played"})

    def structured_intent_bonus(self, query_tokens: set[str], record: GameRecord) -> float:
        sport_intents = self.detect_sport_intents(query_tokens)
        category_intents = self.detect_category_intents(query_tokens)
        if not sport_intents and not category_intents:
            return 0.0

        bonus = 0.0
        name = record.name.lower()
        for sport in sport_intents:
            if self.record_matches_sport_intent(record, sport):
                bonus += 0.05

            title_terms = SPORT_INTENTS[sport].get("canonical_title_terms", set())
            if any(term in name for term in title_terms):
                bonus += 0.15

            if sport == "soccer" and self.record_matches_sport_intent(record, "american_football"):
                bonus -= 0.12

        for category in category_intents:
            if self.record_matches_category_intent(record, category):
                bonus += 0.05

            title_terms = CATEGORY_INTENTS[category].get("canonical_title_terms", set())
            if any(term in name for term in title_terms):
                bonus += 0.15

        if self.requests_popular(query_tokens):
            bonus += 0.10 * self.popularity_score(record)
        return bonus

    @staticmethod
    def constraint_bonus(query_tokens: set[str], record: GameRecord) -> float:
        bonus = 0.0
        checks = 0

        platform_terms = {
            "windows": "windows",
            "pc": "windows",
            "mac": "mac",
            "linux": "linux",
        }
        for term, field in platform_terms.items():
            if term in query_tokens:
                checks += 1
                if record.raw.get(field):
                    bonus += 1.0

        if "free" in query_tokens:
            checks += 2
            if record.raw.get("price") == 0:
                bonus += 2.0

        return bonus / checks if checks else 0.0
