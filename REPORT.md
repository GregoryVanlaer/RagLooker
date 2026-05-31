# Assignment 3 - A Text-Based Game Recommender with LLMs

## Technology stack

The system is a local Flask web app (the provided scaffold's `search()` JSON
contract was kept intact, so the existing frontend and API endpoints work
unchanged). Everything runs locally; no cloud LLM calls.

- **Language / app:** Python 3.13, Flask, `uv` for environment management.
- **Data:** `steam_games_reviews_25.sqlite` - about 39k games and 7.7M English
  reviews (up to 500 recent reviews per game), scraped to early April 2026.
- **Lexical retrieval:** `rank-bm25` (BM25Okapi) over a per-game text document.
- **Semantic retrieval:** `nomic-embed-text` embeddings (via Ollama) indexed with
  `faiss-cpu` + `numpy`.
- **Reasoning / generation:** local LLMs through Ollama.

Models tried (all local):

| Role                              | Models                                              |
| --------------------------------- | --------------------------------------------------- |
| Chat / planning / rerank / answer | `llama3.1:8b` (default), `qwen3:14b`, `gemma4:e4b`  |
| Embeddings                        | `nomic-embed-text`                                  |
| Baseline                          | deterministic no-LLM mode (fast, fully reproducible) |

Throughout, we leaned on fixed prompt sets and small comparison scripts to
measure each change rather than judging by eye - this is how we decided which
ideas to keep.

## Final model / configuration

![RAGLooker recommendation pipeline](docs/architecture.png)

*Figure 1 - The final pipeline. Green = deterministic stages, blue = local-LLM
stages (llama3.1:8b), purple = embedding model (nomic-embed-text), amber =
strategy router (combines all three).*

The default run (`uv run app.py`) indexes all games and enables BM25 + FAISS
embeddings + review stats, LLM query planning, the **strategy router** (with both
its embedding-based and LLM stages, plus concept expansion), LLM reranking, and
LLM answer generation; `llama3.1:8b` at temperature 0.2. Offline profiles and
raw-review retrieval remain available but off by default. The strategy router
adds per-query routing on top of the planner - see "Query understanding and
routing" below - at some extra latency and run-to-run variability from its LLM stage.

**The layers, top to bottom.** *Query planning* rewrites the user's request into
better retrieval terms - expanding it with related keywords and noting anything
to exclude (e.g. "like Call of Duty but not Call of Duty"). *Strategy
routing* then decides which retrieval recipe to use: a deterministic router
classifies the query first (keyword rules plus an embedding-similarity check that
catches abstract/mood queries by meaning), and assigns a confidence; only when
that confidence is low does the system consult the LLM router to settle the
ambiguous case (a high-confidence deterministic decision is kept as-is). So the
fast, reproducible path handles most queries and the LLM is spent only where it
helps. *Retrieval* then runs the selected routes - BM25 over metadata, structured
intent and popularity routes, grounded LLM title suggestions, and FAISS semantic
search - because no single route covers every query type. *Scoring*
deterministically combines text relevance, metadata overlap, quality/popularity,
query constraints, and agreement across routes. *Reranking* asks the LLM to pick
the final five from the scored candidates. *Answer generation* writes a short
explanation grounded only in those games.

**Core insight.** Across every stage, recommendation quality was ultimately
bounded by *how each game is described* - its facets (genres, tags, reviews,
and derived signals). Most progress came from turning the catalog into richer,
more matchable descriptions and then routing each query to the right facet.
Where a facet is missing (store metadata has no "reflex demand" field) or a game
is simply absent (Rocket League is not in the database, so "car football" can
only return arcade soccer), no model can recover it. Great recommendations
depend on faceted labelling of the catalog at least as much as on the model.

## What we tried

We built the system in sequence; the steps group into six themes.

**1. From random to lexical retrieval.** The scaffold returned random games. We
first gave every game a single searchable text document (title, descriptions,
genres, categories, tags, developers) with high-signal fields emphasized, then
replaced random selection with BM25. This produced the first real behavior:
"story rich detective mystery" returned Sherlock Holmes and Nancy Drew titles.
Limitation: BM25 only matches words, so "cozy" and "relaxing" stay unrelated.

**2. Ranking with structured signals.** Top BM25 is not the best pick, so we
reranked candidates by combining text relevance with genre/tag/category overlap,
quality/popularity (from review and recommendation counts), and explicit
constraints (`free`, `linux`). Example: "competitive tactical multiplayer
shooter" moved Counter-Strike and Rainbow Six to the top instead of incidental
keyword matches.

**3. Grounded answers with local LLMs.** We replaced the canned answer with an
Ollama-generated explanation that may only use the retrieved candidates, with a
deterministic fallback if the model is down or returns nothing. This is the RAG
step: retrieval controls the evidence, the LLM turns it into prose. We compared
several local models here (see below).

**4. Player reviews as evidence.** Store metadata misses how a game actually
plays. We added review-derived signals two ways: lightweight aggregate review
*stats* (kept on by default as popularity/reception evidence), and an optional
offline step that summarizes raw reviews into structured *profiles* (core
experience, difficulty, reflex demand, narrative focus, likes/dislikes). Profiles
help abstract prompts ("mentally demanding, not based on fast reflexes") because
they make experiential facets searchable that metadata never states.

**5. Query understanding and routing.** Raw user words are a poor query. An LLM
planner rewrites requests - mapping cultural references ("batmobile" ->
Batman/Arkham) and separating "like X but not X". On top of the planner we added
a **strategy router** that picks the retrieval recipe per query, in three layers
that we built and evaluated in turn:

- *Deterministic router* - keyword rules map a query to a strategy (popular sport,
  cultural reference, abstract/mood, etc.). Fast and predictable, but blind to
  paraphrase and occasionally misroutes.
- *Embedding (anchor) router* - detects abstract/preference queries by semantic
  similarity to fixed concept anchors instead of keywords, so "a game that feels
  like being lost in an alien ocean" routes to the profile/semantic recipe even
  with no shared words. Deterministic and cheap; in our tests it had the best
  recall on abstract prompts, bounded by how close a query sits to an anchor.
- *LLM router* - resolves the remaining low-confidence cases. Broadest coverage,
  but slower and somewhat inconsistent run-to-run.

All three have deterministic fallbacks, so the app still works without a model.
Evaluation drove the order here: each router was added because fixed-prompt runs
showed the previous one missing a class of queries. The final version turns the
full router on by default; lighter modes (router off, or deterministic-only)
remain available via environment variables for faster or fully reproducible runs.

**6. Semantic retrieval.** FAISS embeddings add meaning-based matching for
queries that share little vocabulary with the catalog ("a game that feels like
being lost in an alien ocean" -> Subnautica). We also experimented with
embedding the games' profile text, which sharpens abstract-intent matches further.

A few small refinements had outsized value:

- **Short-token matching fix:** structured candidates (e.g. NBA 2K for "popular
  basketball game") were being dropped by a pool cutoff; promoting them fixed
  popular-title queries.
- **Weak-filler penalty:** when a query has a clear structured intent, a
  candidate that arrived only via plain text retrieval with weak metadata overlap
  is down-weighted - this cleans up noisy final slots.
- **Planner guardrails** reduce intent drift (the LLM inventing unrelated
  domains), and **merging deterministic hints into the LLM plan** prevents
  forgotten latent references (e.g. a franchise the model dropped).
- **Diversity reranking:** the top results avoid stacking near-duplicates from the
  same franchise or sport family (e.g. several NBA 2K or Madden entries in a row),
  so the five recommendations feel varied.
- **Guarded concept expansion:** abstract queries ("comfy", "relaxing") get related
  terms added to improve recall, but expansion is blocked for clear structured
  queries (sports, franchises) so it does not pull precise queries off-target.
- **Generic popularity guardrail:** broad requests like "the most popular games"
  stay anchored to globally popular titles instead of letting embeddings or niche
  text matches surface obscure games.
- **JSON repair with fallback:** the local LLM sometimes returns malformed JSON
  during reranking; the system repairs it, and if repair fails it falls back to
  deterministic ranking, so the app stays stable when the model misbehaves.

## Local model comparison

Same seven prompts through the full pipeline:

| Mode                   | Time (7 prompts) | Notes                                                  |
| ---------------------- | ---------------: | ------------------------------------------------------ |
| deterministic (no LLM) |            27.5s | fastest, fully reproducible, weaker phrasing           |
| `gemma4:e4b`           |           137.0s | fast, but more JSON-format instability                 |
| `llama3.1:8b`          |           162.6s | best balance of quality, stability, runtime -> default |
| `qwen3:14b`            |           169.6s | strongest on reasoning-heavy prompts, heaviest         |

The deterministic mode is the robust floor; the LLM modes mainly buy better
explanations and somewhat better reranking. We chose `llama3.1:8b` as the
default because it was the most stable of the LLM options at acceptable speed,
and kept the model configurable so the others can be swapped in.

## Evaluation

The table below walks up the system layer by layer. Each row is a query that the
layers before it could not handle, and the mechanism that finally made it work -
so reading top to bottom shows the capability the system gained at each step.

| Query | Decisive mechanism (and why earlier builds failed) | Top results |
| --- | --- | --- |
| `story rich detective mystery game` | **BM25 lexical retrieval** - the scaffold returned random games; BM25 is the first stage that actually reads the query | Jenny LeClue, The Testament of Sherlock Holmes, Nancy Drew: Secrets Can Kill |
| `competitive tactical multiplayer shooter` | **Metadata + quality reranking** - raw BM25 surfaced incidental keyword matches (GoD Factory, Altitude); reranking on genre/tag overlap promotes true matches | Counter-Strike: Source, Counter-Strike 2, Rainbow Six Siege |
| `popular basketball game` | **Popularity signals** - keyword search favored indie/VR basketball; review and recommendation counts surface the mainstream title | NBA 2K25, Freestyle 2: Street Basketball, NBA 2K26 |
| `a game like call of duty but not the same franchise` | **LLM query planning** - keyword retrieval returned only Call of Duty games; the planner expands the intent and applies the exclusion | Battlefield 2042, BattleBit Remastered, Hell Let Loose |
| `a game that feels like being lost in an alien ocean` | **Embedding router** - the query shares no words with the catalog, so keyword-based routing leaves it on the generic recipe; matching the query against fixed concept anchors by meaning routes it to semantic retrieval | Subnautica, Subnautica: Below Zero, ABZU |
| `a game where I can build a spaceship from parts and test if it works` | **LLM router** - low router confidence and no anchor match, so the deterministic router misroutes (drops Kerbal Space Program for Starship Corporation); the LLM router reads the full intent and restores the right recipe | Kerbal Space Program, Trailmakers, TerraTech Worlds, Space Engineers, Besiege |

Each mechanism only earns its place because the fixed-prompt evaluations showed
the previous build failing on that class of query - the table is, in effect, the
sequence of those evaluation findings.

## Conclusion

The project replaced a random scaffold with a practical local RAG recommender:
multi-route retrieval, deterministic scoring, LLM reranking, and grounded
answers, evaluated continuously against fixed prompts. It works well when the
wanted game is well represented in the catalog and degrades gracefully (and
deterministically) when the LLM is unavailable. The recurring lesson is that the
ceiling on recommendation quality is set by how richly games are labelled and
described - the better the facets, the better the match - which is why so much of
the work was about enriching descriptions and routing queries to the right one.
