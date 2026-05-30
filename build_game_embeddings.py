from __future__ import annotations

import time

from recommender import (
    DB_PATH,
    EMBEDDING_BACKEND,
    EMBEDDING_MODEL,
    ENABLE_EMBEDDING_RETRIEVAL,
    MAX_GAMES,
    GameSearchEngine,
)


def main() -> None:
    started = time.perf_counter()
    if not ENABLE_EMBEDDING_RETRIEVAL:
        print("RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL is disabled.")
        print("Run with: $env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL='1'; uv run build_game_embeddings.py")
        return

    max_games_label = MAX_GAMES if MAX_GAMES is not None else "all"
    print(f"Building/loading game embeddings for {max_games_label} games")
    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Backend: {EMBEDDING_BACKEND}")
    print("If no cache exists, progress is printed once per embedding batch.")

    engine = GameSearchEngine(DB_PATH)
    if engine.embedding_matrix is None:
        print("Embedding matrix is unavailable. Check that Ollama is running and the embedding model is pulled.")
        return

    elapsed = time.perf_counter() - started
    rows, columns = engine.embedding_matrix.shape
    backend = "faiss" if engine.faiss_index is not None else "numpy"
    print(f"Embedding matrix ready: {rows} x {columns}")
    print(f"Active backend: {backend}")
    print(f"Elapsed seconds: {elapsed:.2f}")


if __name__ == "__main__":
    main()
