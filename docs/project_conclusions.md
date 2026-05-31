# Raglooker Project Conclusions

## Overall Result

The project evolved from a random game picker into a local RAG-style Steam recommender. It now combines structured game metadata, BM25 keyword retrieval, optional FAISS embedding retrieval, local LLM query planning, LLM reranking, optional review/profile evidence, and grounded answer generation.

The main conclusion is that no single retrieval method works best for every query. The strongest setup depends on what kind of request the user gives.

## What Works Well

### Clean Quality Baseline

The clean quality baseline uses:

```text
all games
LLM query planning on
LLM reranking on
LLM answer generation on
review retrieval off
game profiles off
LLM concept expansion off
```

This works best for broad, common, or world-knowledge-heavy prompts:

```text
the most popular games
a popular basketball game
a football game most people would know
I want to use my batmobile
```

The reason is that the LLM planner can translate vague or cultural references into useful retrieval hints. For example, `Batmobile` becomes Batman / Arkham-style games. Then the deterministic search engine finds matching database records, and the LLM reranker chooses from those grounded candidates.

This mode is a good final demo baseline because it is relatively stable and easy to explain.

### Quality Plus

The quality-plus setup keeps the clean baseline but adds:

```text
review stats on
FAISS embedding retrieval on
embedding model: nomic-embed-text
embedding weight: 0.25
embedding route pool size: 80
```

It still keeps these disabled:

```text
game profiles
LLM concept expansion
review retrieval
```

This is useful when we want a bit more semantic retrieval and popularity/reception evidence without changing the system too aggressively. Review stats are safer than raw review retrieval because they add aggregate evidence rather than noisy individual comments.

Quality-plus is now a practical default because it gives some embedding benefit while keeping the more unstable experimental layers off.

### Profile-Aware Mode

The profile mode uses offline LLM-generated game profiles. These profiles add fields such as:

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

This helps most with abstract semantic prompts:

```text
I want something mentally demanding, not based on fast reflexes
I want a game where choices and story matter more than combat
Give me a game where I can command a squad of soldiers turn by turn
I want a relaxing game about fishing with progression
```

Metadata alone often does not contain phrases like `low reflex demand`, `strategic depth`, or `meaningful choices`. Profiles make those ideas searchable and explainable.

Profile-aware embeddings are especially strong because FAISS can search over the profile text, not just title, tags, genres, and short descriptions.

## Main Trade-Offs

### BM25

BM25 is fast and reliable for explicit words:

```text
basketball
detective
fishing
turn-based
restaurant
football manager
```

Its weakness is semantic understanding. If the user says something abstract, BM25 may miss relevant games unless the exact words appear in metadata.

### Embeddings

Embeddings help with semantic similarity and synonym-like matching. They are useful when the query meaning is close to a game's description but not an exact keyword match.

However, embeddings only understand the text they were built from. Metadata-only embeddings cannot search for profile facts such as `low reflex demand` if that text was not included in the embedding document. This is why profile-aware embeddings required a separate cache.

Embeddings also do not guarantee compositional intent reasoning. A short query like `car football` can still drift toward ordinary soccer unless the planner first rewrites it as vehicle soccer / arcade car football.

### LLM Query Planning

LLM planning improves flexibility. It can use world knowledge to infer:

```text
Kobe Bryant -> basketball / NBA 2K
Batmobile -> Batman / Arkham
football, without NFL/Madden -> global football / soccer
```

The trade-off is that it can drift or invent unnecessary domains. It is also slower than deterministic planning and depends on the local Ollama model returning valid JSON.

### Deterministic Planner

The deterministic planner is fast, predictable, and useful as a fallback when the LLM is unavailable or returns invalid JSON.

Its weakness is that it is handcrafted. Every new special case, such as vehicle football or football management, needs explicit logic unless a richer learned/profile-based representation covers it.

### LLM Reranking

LLM reranking usually improves the final top results because it can compare candidate games against the user's intent more intelligently than raw retrieval scores.

The cost is latency and possible JSON-format failures. The project keeps deterministic fallback ranking so the system still works when reranking fails.

### Review Retrieval

Review retrieval can expose player language that metadata misses, but individual reviews are noisy. It can strongly change the candidate pool and sometimes destabilize results.

Review stats are safer because they provide aggregate popularity/reception signals without injecting raw review text.

### Offline Game Profiles

Profiles improve deep semantic retrieval and explanations, especially for difficulty, reflex demand, complexity, narrative focus, and player sentiment.

The main limitation is coverage. The available profile file contains profiles for about 1904 games, while the full database contains many more games. This means profile mode can bias results toward profiled games and may miss unprofiled games.

Profiles are also expensive to build offline because each profile requires LLM processing over game/review evidence.

## Why Features Are Disabled in Some Scripts

The scripts disable features to create controlled, repeatable modes. This prevents old environment variables from leaking from one experiment into another.

For example:

```text
run_app_quality.ps1
```

keeps a clean LLM planning/reranking baseline.

```text
run_app_quality_plus.ps1
```

adds safer evidence sources such as review stats and embeddings.

```text
run_app_profiles.ps1
```

enables the more experimental profile-aware setup for abstract semantic queries and richer explanations.

Disabling a feature does not mean the feature is bad. It means that feature is not always the right default for every query type or demo goal.

## Recommended Use

Use the clean quality or quality-plus setup for the final general demo. These modes are best for broad popularity, sports, franchises, famous-title references, and common recommendation requests.

Use the profile-aware setup when demonstrating deeper semantic understanding, such as low-reflex strategy, narrative choice, complex systems, or player-liked/player-disliked explanations.

Use deterministic fallback behavior as a robustness story: even when the LLM is unavailable or returns invalid JSON, the recommender can still produce grounded results.

## Strategy Router Evaluation (Five-Mode Comparison)

We ran a controlled five-mode comparison (`compare_strategy_router.py`, output `.cache/strategy_router_comparison_20260530_164712.txt`) over 14 prompts to test whether the strategy router and game profiles improve the final results or mostly add cost, relative to the clean quality and quality-plus setups described above. LLM answer generation was disabled so the comparison isolates routing, retrieval, and reranking.

### What the router changes, and what it does not

On popular, franchise, and named-reference prompts the router and profiles changed nothing useful. For 6 of 14 prompts (`a popular basketball game`, `a football game most people would know`, `I want to use my batmobile`, `I want something mentally demanding`, `command a squad turn by turn`, `survive in winter`) every mode returned the same top-1. This confirms the earlier conclusion: for this query family, the clean quality or quality-plus setup is the right choice, and the extra layers only add latency.

The router earns its cost on abstract constraint and mood prompts:

- `solve murders without much combat` is the clearest win. The baseline returned mostly Sherlock Holmes adventure titles, while the router surfaced pure-deduction, combat-free games (`Return of the Obra Dinn`, `The Case of the Golden Idol`) that match the "without much combat" constraint far better. Its `abstract_profile_semantic` route promoted exactly the games the keyword-led baseline buried.
- `car football` (a compositional query whose ideal answer, Rocket League, is absent from the DB): the router avoided the plain `FIFA 22` trap and returned `Golazo! Soccer League`, while the baseline and the profile mode still led with FIFA. This reinforces that short compositional queries need planner/router guardrails.
- `lost in an alien ocean`: all modes agreed on Subnautica, but concept expansion additionally surfaced atmospheric semantic matches (`In Other Waters`, `Beyond Blue`, `Harold Halibut`), giving a richer set for a mood query.

The router can also regress. On `build a spaceship from parts and test if it works`, every mode kept `Kerbal Space Program` (the ideal answer) at #1 except `router_deterministic`, which demoted it for `Starship Corporation`. The LLM router corrected this, which is the main argument for preferring the LLM router over the deterministic one when the router is used at all.

### Cost

The full sweep took about 2.4 hours of measured search time (~143 min). Per-prompt means: baseline 111s, quality-plus 113s, deterministic router 118s, LLM router 141s, profiles 130s. `router_llm` is the most expensive because it adds an LLM strategy-router call plus concept expansion and triggered several JSON-repair retries. The latency is dominated by repeated local `llama3.1:8b` CPU calls, not data loading (caches were warm). This makes the all-modes comparison an offline analysis tool, not an interactive path.

### Router conclusion

- Default to clean quality / quality-plus.
- Reserve the strategy router for abstract intent / mood / constraint prompts, where semantic re-routing surfaces games the baseline misses.
- Prefer the LLM router over the deterministic router for stability: it costs more but avoids deterministic-route regressions on strong baseline answers.
- Game profiles showed no unique win on this prompt set and sometimes fell back toward baseline behaviour, consistent with their limited coverage (~1904 profiled games). They remain valuable for explanation depth (see Profile-Aware Mode above), not as a general top-5 improver here.

## Embedding-Based Routing (Closing the Keyword Blind Spot)

The strategy router classifies a query as "abstract / preference" by exact keyword matching against a hardcoded set. That is blind to paraphrase: a query can be clearly abstract while using none of the listed words (e.g. "a game that feels like being lost in an alien ocean"), so it falls through to the generic plan. Earlier, only the LLM strategy router rescued such queries, and inconsistently.

We added embedding-based ("semantic") routing (`RAGLOOKER_ENABLE_EMBEDDING_ROUTER`, default off). It embeds the query and two fixed concept anchors (an "abstract" anchor describing mood/difficulty/narrative/survival experiences, and a "concrete" anchor describing named games/sports/franchises) and routes to the abstract plan when the **contrastive margin** `cos(query, abstract) - cos(query, concrete)` clears a threshold. The margin is essential: an absolute cosine separated abstract from concrete poorly (concrete queries also score high on the abstract anchor), but the margin separates cleanly (abstract ~+0.01..+0.16, concrete negative), so a 0.0 threshold works. Cost is one cached embedding call — no LLM generation.

A targeted comparison (`compare_router_abstract.py`, 12 abstract/figurative prompts with no keyword overlap, reranking disabled to isolate routing; `.cache/router_abstract_comparison_20260531_095717.txt`, clean run, 0 errors):

| Router | routed abstract | mean latency |
| --- | ---: | ---: |
| keyword only | 0 / 12 | 78.9s |
| embedding | 12 / 12 | 80.9s |
| LLM router | 8 / 12 | 96.3s |

The embedding router caught every abstract query and is fully deterministic; the keyword router caught none; the LLM router caught 8 (missing "detective piecing together clues", "calm game to unwind", "outwit my opponents", "haunting atmosphere") and was the slowest. Results improved too — for "a game about quiet grief and slowly letting go" the embedding route dropped a weaker keyword hit (Forgotten Hope) for more on-theme memory/loss titles (Reviver, Before I Forget).

This refines the router conclusion above. The LLM router's main demonstrated value — re-routing abstract/mood queries to semantic retrieval — is reproduced by the embedding router more cheaply, deterministically, and with higher recall (12/12 vs 8/12). For abstract-intent detection, prefer the embedding router over the LLM router. Caveat: this test measured recall on abstract prompts; precision was spot-checked on concrete controls (none wrongly upgraded), but a larger concrete control set is warranted before enabling by default. The 12/12 is also **anchor-bounded** — all 12 prompts were mood/atmosphere flavored, i.e. semantically near the single abstract anchor; a follow-up off-anchor test caught only 5/8 abstract preferences unlike the anchor (art style, humor, customization, procedural replayability). So the embedding router widens the keyword router's blind spot rather than removing it, and would benefit from multiple concept anchors.

## Final Conclusion

The project shows that a practical local recommender benefits from multiple retrieval layers rather than one magic model. BM25 gives speed and exact matching, embeddings add semantic matching, LLM planning adds world knowledge and query interpretation, LLM reranking improves final selection, and offline profiles add deeper game understanding.

The strongest lesson is that retrieval quality depends on both the query type and the available evidence. Popular or franchise-based queries work best with LLM planning plus grounded database lookup. Abstract intent queries benefit from profile-aware embeddings. Short compositional queries still need planner guardrails. Missing database items, such as Rocket League for `car football`, cannot be recommended no matter how good the model is.
