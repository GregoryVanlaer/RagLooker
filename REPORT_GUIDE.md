# RAGLooker Report Guide

This guide explains how to write a report about the completed RAGLooker project.

 It should tell a clear story:

```text
The assignment started with a random recommender scaffold.
We replaced it with a local RAG-style Steam recommender using retrieval, ranking, local LLMs, and grounded answer generation.
We compared several pipeline variants and selected a practical final configuration.
```

## Recommended Report Structure

## 1. Introduction

Explain the task.

Suggested content:

```text
The goal was to build a text-based recommender system over a Steam games database.
The provided scaffold returned random games, so the project focused on replacing random retrieval with meaningful candidate retrieval, ranking, and LLM-grounded answer generation.
```

Mention the final system:

```text
The final system is a local Flask application where users type natural-language game requests and receive ranked Steam game recommendations with an LLM-generated explanation.
```

## 2. Dataset

Describe the SQLite database.

Use:

```text
steam_games_reviews_25.sqlite
```

Mention:

```text
games table: about 39k Steam games
reviews table: about 7.7M English Steam reviews
scraped up to early April 2026
only games with more than 25 reviews were included
up to 500 recent English reviews per game
```

Useful game fields:

```text
name
short_description
about_the_game
detailed_description
genres
categories
tags
developers
publishers
positive/negative review counts
recommendations
price
platforms
release date
```

## 3. Baseline Problem

Explain what was wrong with the original scaffold.

Suggested wording:

```text
The scaffold worked end-to-end but returned random games and random scores. It did not use the user query, game metadata, reviews, embeddings, or an LLM. Therefore, the first objective was to create a real retrieval pipeline while preserving the JSON shape expected by the Flask frontend.
```

## 4. Final System Architecture

Describe the final pipeline.

Recommended diagram:

```text
User query
  -> LLM/deterministic query planning
  -> BM25 metadata retrieval
  -> structured intent and title-suggestion routes
  -> FAISS semantic embedding retrieval
  -> deterministic scoring
  -> LLM reranking
  -> LLM answer generation
  -> Flask UI
```

Mention that the final base mode is:

```text
quality-plus defaults via uv run app.py
```

Final base configuration:

```text
all games
BM25 metadata retrieval
review stats enabled
FAISS embeddings enabled
LLM query planning enabled
LLM reranking enabled
LLM answer generation enabled
offline profiles disabled by default
review text retrieval disabled by default
model: llama3.1:8b
temperature: 0.2
```

## 5. Game Text Representation

Explain how structured metadata became searchable text.

Suggested content:

```text
Each game is converted into a text document combining its title, descriptions, genres, categories, tags, developers, and publishers. High-signal fields such as title, genres, and tags are emphasized because they are more important for retrieval than incidental words in long descriptions.
```

Explain why this matters:

```text
BM25 and embedding models both need text documents. The database stores many separate fields, so the recommender first creates a unified representation per game.
```

## 6. Retrieval Methods

Describe the retrieval routes.

### BM25

Explain:

```text
BM25 retrieves games whose searchable text matches the query. It works well for explicit terms such as "basketball", "detective", "fishing", or "turn-based".
```

### Structured Intent Routes

Explain:

```text
The system includes deterministic intent handling for common recommendation patterns such as sports, hard games, detective games, restaurant management, machine-building sandbox games, football management, and low-reflex strategy games.
```

Give examples:

```text
"a popular basketball game" -> NBA 2K title hints
"I want to use my batmobile" -> Batman / Arkham hints
"not based on fast reflexes" -> low-reflex strategy/tactics hints
```

### FAISS Embeddings

Explain:

```text
The final base mode also uses FAISS with nomic-embed-text embeddings. This adds semantic retrieval, helping when the query meaning is not captured by exact word matching.
```

### Review Stats

Explain:

```text
Review statistics are enabled in the final base mode as lightweight popularity and reception signals. Individual review retrieval is disabled by default to keep the app faster and more stable.
```

## 7. Ranking And Reranking

Explain deterministic ranking:

```text
Candidates are first scored using BM25 relevance, metadata overlap, quality/popularity signals, constraint handling, structured intent bonuses, and route agreement.
```

Explain LLM reranking:

```text
The top candidates are then passed to a local LLM, which chooses the best five app IDs from the provided list. The LLM is instructed to use only the candidates given by the application.
```

Mention JSON repair:

```text
Because local LLMs sometimes return invalid JSON, the system includes a repair attempt. If repair fails, it falls back to deterministic ranking.
```

## 8. LLM Answer Generation

Explain:

```text
After reranking, the LLM receives the selected games and writes a concise grounded recommendation answer. It is instructed not to invent games outside the candidate list.
```

Context passed to the LLM includes:

```text
name
score
route evidence
genres
tags
price
release date
platforms
short description
review snippets if enabled
offline profile evidence if enabled
```

## 9. Local Model Comparison

Use the final model comparison report:

```text
.cache/llm_model_combination_report.txt
```

Models compared:

```text
llama3.1:8b
qwen3:14b
gemma4:e4b
deterministic no-LLM mode
```

Timing for seven prompts:

```text
deterministic_no_llm: 27.5 seconds
llama3.1:8b full LLM: 162.6 seconds
qwen3:14b full LLM: 169.6 seconds
gemma4:e4b full LLM: 137.0 seconds
```

Suggested interpretation:

```text
The deterministic mode is much faster and robust, but the full LLM modes produce better natural-language explanations and sometimes better reranking.
llama3.1:8b was selected as the default because it gave the best balance of quality, stability, and runtime.
qwen3:14b was strong on reasoning-heavy prompts but heavier.
gemma4:e4b was fast but showed more JSON-format instability in this test.
```

## 10. Offline Profile Extension

Use the offline profile comparison report:

```text
.cache/offline_profiles_comparison_report.txt
```

Explain what profiles are:

```text
Offline profiles are LLM-generated summaries for selected games. They condense metadata and review samples into fields such as core experience, difficulty, reflex demand, strategic depth, complexity, narrative focus, what players liked, and what players disliked.
```

Mention:

```text
1904 profiles were available in the tested profile file.
```

Important result:

```text
Profiles improved abstract semantic prompts and explanation quality, especially when combined with profile-aware embeddings.
```

Examples:

```text
alien ocean:
baseline -> Aquamarine, Loddlenaut, Deepest Trench, Subnautica
profiles -> Subnautica, ABZU, Subnautica: Below Zero
```

```text
turn-based squad soldiers:
baseline -> XCOM, Squad, Arma 3, Squad 44, Insurgency
profiles + embeddings -> XCOM: Chimera Squad, XCOM: Enemy Unknown, XCOM 2, Gears Tactics, Into the Breach
```

Timing:

```text
quality_baseline_no_profiles: 141.9 seconds for 6 prompts
quality_with_offline_profiles_bm25: 141.1 seconds
profiles_plus_profile_aware_embeddings: 144.9 seconds
```

Interpretation:

```text
Profiles did not meaningfully increase runtime in this test because most time was spent in LLM planning, reranking, and answer generation.
```

## 11. Evaluation Examples

Include a table like this:

```text
Prompt | Expected behavior | Top recommendations | Judgment | Notes
```

Recommended prompts:

```text
a popular basketball game
I want to use my batmobile
I want something mentally demanding, not based on fast reflexes
I want a game where I can run a restaurant and slowly expand it
a game where I can build weird machines and test them
a game where I manage a football club instead of playing matches
car football
```

Example entries:

```text
Prompt: I want something mentally demanding, not based on fast reflexes
Expected: turn-based or strategic games
Observed: XCOM, Civilization, Neuroshima Hex, Into the Breach, Slay the Spire
Judgment: good
```

```text
Prompt: car football
Expected: Rocket League
Observed: arcade soccer / car-adjacent sports games
Judgment: partial failure
Reason: Rocket League is absent from the local database
```

## 12. Limitations

Include honest limitations.

Recommended points:

```text
Rocket League is not in the local database, so the system cannot return it even though it is the obvious world-knowledge answer for "car football".
```

```text
LLM calls are slow compared with deterministic retrieval.
```

```text
Local LLMs sometimes return invalid JSON, so reranking needs repair/fallback logic.
```

```text
The deterministic planner improves robustness but can become rule-heavy.
```

```text
Offline profiles are useful but currently cover only a subset of games.
```

```text
Embeddings improve semantic retrieval but can introduce semantically related yet less exact candidates.
```

## 13. Future Work

Suggested points:

```text
Build profiles for more games.
```

```text
Use stricter structured output or a more reliable JSON-constrained reranking method.
```

```text
Create a larger benchmark with human relevance labels.
```

```text
Improve UI diagnostics for planning mode, ranking mode, and route evidence.
```

```text
Explore learned reranking or pairwise preference ranking.
```

```text
Tune when embeddings should influence retrieval versus when title/metadata matches should dominate.
```

## 14. Suggested Conclusion

Possible conclusion paragraph:

```text
The final system successfully replaces the random scaffold with a local RAG-style recommender over the Steam database. It combines lexical retrieval, semantic embeddings, structured intent handling, local LLM query planning, LLM reranking, and grounded LLM answer generation. The system performs well on many natural-language recommendation requests, especially when the desired games are represented in the database. The experiments also show important tradeoffs: deterministic retrieval is much faster, LLM stages improve flexibility and explanation quality, and offline profiles improve abstract semantic recommendations but depend on profile coverage. Overall, the project demonstrates how retrieval and local LLMs can be combined into an interpretable game recommendation pipeline.
```

## Files To Reference

Use these files while writing:

```text
HANDOFF_GUIDE.md
IMPLEMENTATION_LOG.md
.cache/llm_model_combination_report.txt
.cache/offline_profiles_comparison_report.txt
evaluation_results_llama3.1_8b.md
evaluation_results_qwen3_14b.md
evaluation_results_gemma4_e4b.md
```

## What Not To Overemphasize

Avoid making the report sound like the system is perfect.

Do not claim:

```text
the recommender always finds the best game
the LLM never hallucinates
the profile mode covers all games
embeddings always improve ranking
```

Instead, frame it as:

```text
a practical local recommender prototype with clear retrieval, reranking, explanation, and evaluation components.
```
