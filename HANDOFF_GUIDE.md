# RAGLooker Handoff Guide

This file is the short guide for someone running or reviewing the project for the first time.

## What This Project Is

RAGLooker is a local Steam game recommender.

The original assignment scaffold returned random games. This version replaces that with a retrieval-augmented recommendation pipeline:

```text
user query
-> query planning
-> candidate retrieval
-> candidate reranking
-> grounded answer generation
-> Flask web UI
```

The recommender uses the local SQLite database:

```text
steam_games_reviews_25.sqlite
```

The main table has about 39k Steam games. The reviews table has about 7.7M reviews.

## Recommended First Run

Use the quality baseline first. This is the most stable final demo mode.

In one PowerShell terminal, make sure Ollama is running:

```powershell
ollama serve
```

In another PowerShell terminal:

```powershell
cd "PATH_TO_THIS_FOLDER\raglooker"
uv sync
ollama pull llama3.1:8b
ollama pull nomic-embed-text
ollama run llama3.1:8b "say ready"
uv run app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Default Direct Run

```powershell
uv run app.py
```

This now uses the quality-plus defaults:

```text
all games
BM25 metadata retrieval
structured intent expansion
review stats enabled
FAISS embedding retrieval enabled
embedding model: nomic-embed-text
LLM query planning
LLM reranking over 12 candidates
LLM answer generation
model: llama3.1:8b by default
temperature: 0.2
timeout: 180 seconds
```

It intentionally disables:

```text
review retrieval
offline game profiles
LLM concept expansion
```

## Main Stable Script

```powershell
.\run_app_quality.ps1
```

This script is the cleaner quality baseline. It is useful if you want the stable metadata-only mode without embeddings or review stats.

It uses:

```text
all games
BM25 metadata retrieval
structured intent expansion
LLM query planning
LLM reranking over 12 candidates
LLM answer generation
model: llama3.1:8b by default
temperature: 0.2
```

It intentionally disables:

```text
review retrieval
review stats
embeddings
offline game profiles
LLM concept expansion
```

This keeps the final demo stable and easier to explain.

## Other Useful Scripts

```powershell
.\run_app_fast.ps1
```

Runs without LLM planning, reranking, or answer generation. Useful when Ollama is unavailable.

```powershell
.\run_app_quality_plus.ps1
```

Adds FAISS embeddings and review stats to the quality baseline. Useful for comparison, not the recommended first demo.

```powershell
.\run_app_profiles.ps1
```

Enables offline game profiles and profile-aware embeddings. This is the experimental semantic mode.

## Important Files

```text
app.py
```

Flask app and API endpoint.

```text
recommender.py
```

Main recommender pipeline: retrieval, ranking, LLM planning, LLM reranking, answer generation.

```text
steam_sqlite.py
```

SQLite loading helpers.

```text
build_game_embeddings.py
```

Builds FAISS/nomic embedding cache.

```text
build_game_profiles.py
```

Builds offline LLM-generated game profiles from metadata and review samples.

```text
IMPLEMENTATION_LOG.md
```

Detailed development log. Use this for report writing and experiment history.

```text
.cache/llm_model_combination_report.txt
.cache/offline_profiles_comparison_report.txt
```

Important final comparison reports.

## How The Pipeline Works

### 1. Query Planning

The system expands vague user language into retrieval-friendly terms.

Example:

```text
I want something mentally demanding, not based on fast reflexes
```

becomes retrieval hints such as:

```text
strategy
turn based
tactical planning
low reflex demand
XCOM
Civilization
Into the Breach
Slay the Spire
```

If Ollama is unavailable, deterministic fallback planning is used.

### 2. Candidate Retrieval

The main baseline uses BM25 over game metadata:

```text
title
short description
about/detailed description
genres
tags
categories
developers/publishers
```

Extra routes can add candidates from:

```text
structured intents
LLM title suggestions
popularity/category matches
embeddings when enabled
profiles when enabled
```

### 3. Ranking And Reranking

The deterministic score combines:

```text
BM25 text match
tag/genre/category overlap
quality/popularity signals
constraint handling
structured intent bonus
route agreement
```

If enabled, the LLM then reranks the top candidates. The reranker must return JSON.

There is a JSON repair step:

```text
invalid reranker JSON
-> ask the model once to repair the JSON
-> if repair fails, deterministic fallback
```

### 4. Answer Generation

The final LLM answer is grounded in the retrieved candidates. It should not recommend games outside the candidate list.

When offline profiles are enabled, the answer prompt can also include:

```text
core experience
difficulty
reflex demand
strategic depth
complexity
narrative focus
what players liked
what players disliked
```

## Good Demo Prompts

Use these to check the app:

```text
a popular basketball game
```

Expected: NBA 2K games near the top.

```text
a football game most people would know
```

Expected: FIFA / EA SPORTS FC / eFootball type results.

```text
I want to use my batmobile
```

Expected: Batman: Arkham Knight near the top.

```text
I want something mentally demanding, not based on fast reflexes
```

Expected: XCOM, Civilization, Into the Breach, Slay the Spire type results.

```text
I want a game where I can run a restaurant and slowly expand it
```

Expected: TasteMaker, Cafeteria Nipponica, PlateUp, Restaurant Empire type results.

```text
a game where I can build weird machines and test them
```

Expected: Scrap Mechanic, Besiege, Gadgeteer, Trailmakers, TerraTech type results.

```text
a game where I manage a football club instead of playing matches
```

Expected: WE ARE FOOTBALL, New Star Manager, Football Manager-style results.

## Known Limitation Prompt

```text
car football
```

Human expectation is Rocket League, but Rocket League is not in this SQLite database. The system cannot return a game that is absent from the corpus.

This is a useful limitation example for the report.

## Common Problems

### Ollama Is Not Running

Symptom:

```text
fallback: ConnectionError
```

Fix:

```powershell
ollama serve
ollama run llama3.1:8b "say ready"
```

### First Query Is Slow

The first query can be slower because:

```text
Ollama loads the model into memory
the search engine initializes indexes
the first LLM call warms up the model
```

### Invalid JSON From LLM Reranker

Symptom:

```text
deterministic-fallback: JSONDecodeError
```

This is expected sometimes. The app now tries one JSON repair call before falling back.

### Missing Cache Files

The quality baseline does not need embedding/profile caches.

The profile script expects:

```text
.cache/game_profiles_model-llama3.1_8b_games-5000_reviews-8.jsonl
```

The profile + embedding mode expects profile-aware embedding cache files. If missing, embeddings may rebuild and take several minutes.

## What To Read First

For a quick review:

```text
1. HANDOFF_GUIDE.md
2. REPORT_GUIDE.md
3. README.md
4. IMPLEMENTATION_LOG.md sections 39-46
5. recommender.py high-level functions:
   - search
   - plan_query
   - retrieve_candidates
   - rank_candidates
   - rerank_with_llm
   - generate_answer
```

## Final Recommended Interpretation

The final system should be presented as:

```text
a local RAG-style Steam recommender using BM25 retrieval, structured intent handling,
local Ollama query planning, LLM reranking, and grounded LLM answer generation.
```

The offline profile and embedding modes are best described as experimental extensions that improve semantic prompts and explanation quality, but are not the main stable demo configuration.
