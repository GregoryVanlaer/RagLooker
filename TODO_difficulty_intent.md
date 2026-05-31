# TODO: Make difficulty intent matching more generic

## Problem

Difficulty is currently modeled by **two parallel systems that don't talk to each other**:

1. **Manual keyword intent** — `CATEGORY_INTENTS["difficult"]` in `recommender.py` (~line 171).
   A static bag of `triggers` / `match_terms` / `expansion` / `canonical_title_terms`
   strings (`difficult`, `soulslike`, `bullet hell`, `metroidvania`, ...).
2. **LLM-extracted structured field** — every game already has
   `game_profile.difficulty` (line 412), plus `reflex_demand`, `strategic_depth`,
   `complexity`, from the review-summarization pipeline (`game_profiles_*.jsonl`).
   This is the generic, normalized axis the model inferred from real reviews.

Query-time difficulty matching ignores the structured axis and instead pattern-matches
strings. The clean semantic axis is sitting right there but unused for ranking.

## Why the manual encoding exists (don't throw it all away)

- **Determinism / debuggability** — you can point at exactly which trigger fired.
- **Cheap recall** — runs on a tokenized string, zero model calls.
- **Cold-start coverage** — catches games that were never profiled (`difficulty = "unknown"`)
  via their Steam tags.

## What's genuinely non-generic (the real problems)

- **Closed trigger vocabulary** — "brutal", "merciless", "kaizo", "no hand-holding",
  "git gud", "permadeath", "one more try" are all difficulty-coded but none fire it.
  Every new phrasing is a manual PR.
- **Conflates the axis with genres** — lumping `metroidvania` / `roguelike` / `bullet hell`
  into "difficult" is a leaky abstraction. A *chill* metroidvania and an *easy* roguelike
  both exist. Genre is being used as a difficulty proxy because it correlates, not because
  it's true.
- **Flat expansion string** — can't express "difficult AND cozy" or weight terms.

## Options (cheapest -> most involved)

### [ ] Option 1 (recommended): route on intent, score on the structured field
- Keep a *small* trigger set just to detect "user cares about difficulty" + polarity (hard vs. easy).
- Rank by `game_profile.difficulty` / `reflex_demand` instead of by `match_terms`.
- Move genre terms (`soulslike`, `bullet hell`, `metroidvania`, ...) out of "difficult"
  into their own genre intents, where they belong.
- Lowest risk, biggest correctness win; reuses work already paid for.

### [ ] Option 2: embedding similarity to an intent prototype
- Embed a short "difficulty intent" description once; cosine-compare the query against it.
- Catches "brutal", "kaizo", "git gud" for free.
- Cost: loses crisp explainability, needs a tuned threshold.

### [ ] Option 3: LLM query understanding
- One structured-extraction call: query -> `{difficulty, mood, genres, negations}`.
- Maximally generic, handles negation + composition natively.
- Cost: latency, a new failure mode, hardest to test deterministically.

## Next step

- [ ] Trace how scoring currently uses (or ignores) `game_profile.difficulty` to size
      Option 1 — determines whether it's a ~20-line refactor or structural.

## Strategy router follow-ups

- [x] Add a feature-gated query strategy router (`RAGLOOKER_ENABLE_STRATEGY_ROUTER`) that chooses which pipeline features should be used per query.
- [x] Add an optional LLM router (`RAGLOOKER_ENABLE_LLM_STRATEGY_ROUTER`) for lower-confidence routing cases, while keeping deterministic high-confidence guardrails.
- [x] Add `compare_strategy_router.py` to compare clean baseline, quality-plus, deterministic router, LLM router, and profile-aware router modes on prompts from the implementation log.
- [ ] Review the generated `.cache/strategy_router_comparison_*.txt` output and record which router decisions improved or hurt results.
- [ ] Add a small confidence/evaluator layer after reranking that can trigger at most one retry with a different strategy when results are obviously off-domain.
- [ ] Add explicit result-quality checks for known failure types:
  - popular/famous query returns obscure low-review games
  - no-combat query returns shooters/action games
  - football management query returns direct football match games
  - vehicle football query returns ordinary FIFA/EA football games
  - abstract low-reflex query returns twitch/action-heavy games
- [ ] Make profile usage more granular than a single on/off mode. Possible route: store and search separate embedding documents for metadata, player-liked evidence, player-disliked evidence, profile fit, and profile anti-fit.
- [ ] Explore open-ended profile differentiators beyond supervised fields:
  - best-fit player preferences
  - bad-fit player preferences
  - differentiators versus similar games
  - hidden strengths
  - common frustration points
  - matching possible intents
- [ ] Add router metrics to reports: selected strategy, source, confidence, enabled tools, unavailable requested tools, and retry reason if any.
- [ ] Consider a budget-aware router mode that skips LLM reranking when deterministic retrieval confidence is high.

## Relevant code references

- `CATEGORY_INTENTS["difficult"]` — `recommender.py:171`
- `detect_category_intents()` — `recommender.py:1295`
- `has_negated_difficulty()` — `recommender.py:1310`
- `record_matches_category_intent()` — `recommender.py:1336`
- expansion applied — `recommender.py:1949`
- `game_profile.difficulty` exposed — `recommender.py:412`
- strategy router — `recommender.py:857`
- router comparison script — `compare_strategy_router.py`
