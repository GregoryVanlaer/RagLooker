from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any


def load_games_from_sqlite(db_path: Path, limit: int | None) -> list[tuple[str, dict[str, Any]]]:
    query = """
        SELECT
            appid,
            name,
            short_description,
            about_the_game,
            detailed_description,
            release_date,
            price,
            header_image,
            windows,
            mac,
            linux,
            positive,
            negative,
            recommendations,
            metacritic_score,
            developers_json,
            publishers_json,
            categories_json,
            genres_json,
            tags_json
        FROM games
        WHERE name IS NOT NULL AND TRIM(name) != ''
        ORDER BY appid
    """
    parameters: tuple[Any, ...] = ()
    if limit is not None:
        query += " LIMIT ?"
        parameters = (limit,)

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query, parameters).fetchall()

    records: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        raw = {
            "name": row["name"] or "Unknown title",
            "short_description": row["short_description"] or "",
            "about_the_game": row["about_the_game"] or "",
            "detailed_description": row["detailed_description"] or "",
            "release_date": row["release_date"],
            "price": row["price"],
            "header_image": row["header_image"],
            "windows": bool(row["windows"]),
            "mac": bool(row["mac"]),
            "linux": bool(row["linux"]),
            "positive": row["positive"] or 0,
            "negative": row["negative"] or 0,
            "recommendations": row["recommendations"] or 0,
            "metacritic_score": row["metacritic_score"],
            "developers": _load_json_value(row["developers_json"], []),
            "publishers": _load_json_value(row["publishers_json"], []),
            "categories": _load_json_value(row["categories_json"], []),
            "genres": _load_json_value(row["genres_json"], []),
            "tags": _load_json_value(row["tags_json"], {}),
        }
        records.append((str(row["appid"]), raw))

    return records


def _load_json_value(payload: str | None, default: Any) -> Any:
    if not payload:
        return default

    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return default


def load_review_snippets_from_sqlite(
    db_path: Path,
    app_ids: list[str],
    reviews_per_game: int,
) -> dict[str, list[dict[str, Any]]]:
    if not app_ids or reviews_per_game <= 0:
        return {}

    placeholders = ",".join("?" for _ in app_ids)
    query = f"""
        SELECT
            appid,
            review,
            voted_up,
            votes_up,
            weighted_vote_score
        FROM (
            SELECT
                appid,
                review,
                voted_up,
                votes_up,
                weighted_vote_score,
                ROW_NUMBER() OVER (
                    PARTITION BY appid
                    ORDER BY
                        voted_up DESC,
                        CAST(weighted_vote_score AS REAL) DESC,
                        votes_up DESC
                ) AS review_rank
            FROM reviews
            WHERE appid IN ({placeholders})
              AND language = 'english'
              AND review IS NOT NULL
              AND TRIM(review) != ''
        )
        WHERE review_rank <= ?
        ORDER BY appid, review_rank
    """

    parameters = [int(app_id) for app_id in app_ids]
    parameters.append(reviews_per_game * 5)

    snippets: dict[str, list[dict[str, Any]]] = {app_id: [] for app_id in app_ids}
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query, parameters).fetchall()

    for row in rows:
        app_id = str(row["appid"])
        if len(snippets.setdefault(app_id, [])) >= reviews_per_game:
            continue
        cleaned_review = _clean_review_text(row["review"] or "")
        if not cleaned_review:
            continue
        snippets[app_id].append(
            {
                "review": cleaned_review,
                "voted_up": bool(row["voted_up"]),
                "votes_up": row["votes_up"] or 0,
                "weighted_vote_score": row["weighted_vote_score"],
            }
        )

    return snippets


def load_review_documents_from_sqlite(
    db_path: Path,
    app_ids: list[str],
    reviews_per_game: int,
) -> dict[str, str]:
    if not app_ids or reviews_per_game <= 0:
        return {}

    documents: dict[str, str] = {}
    chunk_size = 500
    for start in range(0, len(app_ids), chunk_size):
        documents.update(
            _load_review_documents_chunk_from_sqlite(
                db_path,
                app_ids[start : start + chunk_size],
                reviews_per_game,
            )
        )
    return documents


def load_reviews_for_profile_from_sqlite(
    db_path: Path,
    app_id: str,
    limit: int,
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []

    query = """
        SELECT
            review,
            voted_up,
            votes_up,
            weighted_vote_score
        FROM reviews
        WHERE appid = ?
          AND language = 'english'
          AND review IS NOT NULL
          AND TRIM(review) != ''
        ORDER BY
            voted_up DESC,
            CAST(weighted_vote_score AS REAL) DESC,
            votes_up DESC
        LIMIT ?
    """

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query, (int(app_id), limit * 4)).fetchall()

    reviews = []
    for row in rows:
        if len(reviews) >= limit:
            break
        cleaned_review = _clean_review_text(row["review"] or "")
        if not cleaned_review:
            continue
        reviews.append(
            {
                "review": cleaned_review,
                "voted_up": bool(row["voted_up"]),
                "votes_up": row["votes_up"] or 0,
                "weighted_vote_score": row["weighted_vote_score"],
            }
        )
    return reviews


def load_review_stats_from_sqlite(
    db_path: Path,
    app_ids: list[str],
    recent_days: int,
) -> dict[str, dict[str, Any]]:
    if not app_ids:
        return {}

    with sqlite3.connect(db_path) as connection:
        max_timestamp = connection.execute(
            "SELECT MAX(timestamp_created) FROM reviews"
        ).fetchone()[0]

    recent_cutoff = int(max_timestamp or 0) - recent_days * 24 * 60 * 60
    stats: dict[str, dict[str, Any]] = {}
    chunk_size = 500
    for start in range(0, len(app_ids), chunk_size):
        stats.update(
            _load_review_stats_chunk_from_sqlite(
                db_path,
                app_ids[start : start + chunk_size],
                recent_cutoff,
            )
        )
    return stats


def _load_review_stats_chunk_from_sqlite(
    db_path: Path,
    app_ids: list[str],
    recent_cutoff: int,
) -> dict[str, dict[str, Any]]:
    placeholders = ",".join("?" for _ in app_ids)
    query = f"""
        SELECT
            appid,
            COUNT(*) AS review_count,
            SUM(CASE WHEN voted_up = 1 THEN 1 ELSE 0 END) AS positive_review_count,
            SUM(CASE WHEN voted_up = 0 THEN 1 ELSE 0 END) AS negative_review_count,
            SUM(COALESCE(votes_up, 0)) AS votes_up_total,
            AVG(COALESCE(votes_up, 0)) AS votes_up_average,
            AVG(CAST(weighted_vote_score AS REAL)) AS weighted_vote_score_average,
            AVG(CASE WHEN steam_purchase = 1 THEN 1.0 ELSE 0.0 END) AS steam_purchase_ratio,
            AVG(CASE WHEN received_for_free = 1 THEN 1.0 ELSE 0.0 END) AS received_for_free_ratio,
            AVG(CASE WHEN written_during_early_access = 1 THEN 1.0 ELSE 0.0 END) AS early_access_review_ratio,
            AVG(CASE WHEN primarily_steam_deck = 1 THEN 1.0 ELSE 0.0 END) AS steam_deck_review_ratio,
            AVG(CASE WHEN refunded = 1 THEN 1.0 ELSE 0.0 END) AS refund_ratio,
            SUM(CASE WHEN timestamp_created >= ? THEN 1 ELSE 0 END) AS recent_review_count,
            SUM(CASE WHEN timestamp_created >= ? AND voted_up = 1 THEN 1 ELSE 0 END) AS recent_positive_review_count
        FROM reviews
        WHERE appid IN ({placeholders})
        GROUP BY appid
    """
    parameters: list[Any] = [recent_cutoff, recent_cutoff]
    parameters.extend(int(app_id) for app_id in app_ids)

    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query, parameters).fetchall()

    stats = {}
    for row in rows:
        review_count = int(row["review_count"] or 0)
        positive_count = int(row["positive_review_count"] or 0)
        negative_count = int(row["negative_review_count"] or 0)
        recent_count = int(row["recent_review_count"] or 0)
        recent_positive_count = int(row["recent_positive_review_count"] or 0)
        stats[str(row["appid"])] = {
            "review_count": review_count,
            "positive_review_count": positive_count,
            "negative_review_count": negative_count,
            "positive_ratio": positive_count / review_count if review_count else 0.0,
            "negative_ratio": negative_count / review_count if review_count else 0.0,
            "votes_up_total": int(row["votes_up_total"] or 0),
            "votes_up_average": float(row["votes_up_average"] or 0.0),
            "weighted_vote_score_average": float(row["weighted_vote_score_average"] or 0.0),
            "steam_purchase_ratio": float(row["steam_purchase_ratio"] or 0.0),
            "received_for_free_ratio": float(row["received_for_free_ratio"] or 0.0),
            "early_access_review_ratio": float(row["early_access_review_ratio"] or 0.0),
            "steam_deck_review_ratio": float(row["steam_deck_review_ratio"] or 0.0),
            "refund_ratio": float(row["refund_ratio"] or 0.0),
            "recent_review_count": recent_count,
            "recent_positive_review_count": recent_positive_count,
            "recent_positive_ratio": recent_positive_count / recent_count if recent_count else 0.0,
        }
    return stats


def _load_review_documents_chunk_from_sqlite(
    db_path: Path,
    app_ids: list[str],
    reviews_per_game: int,
) -> dict[str, str]:
    placeholders = ",".join("?" for _ in app_ids)
    query = f"""
        SELECT
            appid,
            review,
            voted_up,
            votes_up,
            weighted_vote_score
        FROM (
            SELECT
                appid,
                review,
                voted_up,
                votes_up,
                weighted_vote_score,
                ROW_NUMBER() OVER (
                    PARTITION BY appid
                    ORDER BY
                        voted_up DESC,
                        CAST(weighted_vote_score AS REAL) DESC,
                        votes_up DESC
                ) AS review_rank
            FROM reviews
            WHERE appid IN ({placeholders})
              AND language = 'english'
              AND review IS NOT NULL
              AND TRIM(review) != ''
        )
        WHERE review_rank <= ?
        ORDER BY appid, review_rank
    """

    parameters = [int(app_id) for app_id in app_ids]
    parameters.append(reviews_per_game * 4)

    documents: dict[str, list[str]] = {app_id: [] for app_id in app_ids}
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query, parameters).fetchall()

    for row in rows:
        app_id = str(row["appid"])
        if len(documents.setdefault(app_id, [])) >= reviews_per_game:
            continue
        cleaned_review = _clean_review_text(row["review"] or "")
        if not cleaned_review:
            continue
        sentiment = "positive" if row["voted_up"] else "negative"
        documents[app_id].append(f"{sentiment} review: {cleaned_review}")

    return {
        app_id: " ".join(reviews)
        for app_id, reviews in documents.items()
    }


def _clean_review_text(review: str) -> str:
    review = re.sub(r"\s+", " ", review).strip()
    if len(review) < 40:
        return ""

    if not _looks_like_english(review):
        return ""

    return review


def _looks_like_english(review: str) -> bool:
    tokens = re.findall(r"[a-z]+", review.lower())
    if not tokens:
        return False

    ascii_letters = sum(len(token) for token in tokens)
    letters = sum(1 for char in review if char.isalpha())
    if letters and ascii_letters / letters < 0.75:
        return False

    common_words = {
        "a",
        "about",
        "and",
        "are",
        "as",
        "but",
        "for",
        "game",
        "good",
        "great",
        "have",
        "in",
        "is",
        "it",
        "like",
        "not",
        "of",
        "on",
        "play",
        "the",
        "this",
        "to",
        "with",
        "you",
    }
    common_count = sum(1 for token in tokens if token in common_words)
    return common_count >= 2
