# RAGLooker Implementation Log

This log records the recommender-system work step by step. Each part explains what we changed and the idea behind it, so it can also support the final report.

## Part 0 - Task Understanding

### What we found

The project is a Flask web app for recommending Steam games from a SQLite database. The current recommender in `recommender.py` is only a scaffold:

- it loads a subset of game records
- it retrieves random games
- it assigns random scores
- it generates a canned answer
- it does not use reviews
- it does not use embeddings or an LLM

The Flask API expects `search()` to keep returning the same JSON shape:

```python
{
    "matches": [...],
    "answer": "...",
    "meta": {...}
}
```

### Goal

Replace the dummy recommender with a real text-based recommender system while keeping the frontend and backend API working.

### Planned parts

1. Inspect the existing code and database access layer.
2. Build a useful game text representation from metadata.
3. Replace random retrieval with real candidate retrieval.
4. Replace random ranking with meaningful relevance scoring.
5. Generate a useful recommendation answer from the ranked matches.
6. Test the Flask app and document the final technology stack.

### Core idea

This is a Retrieval-Augmented Generation style task. The system should first retrieve relevant games from the database, then use the retrieved context to produce a grounded recommendation answer. The LLM should not invent arbitrary games; it should explain recommendations based on games that were actually found in the dataset.

## Part 1 - Inspect the Existing Code and Database Access

### What we inspected

We inspected these files:

- `app.py`
- `recommender.py`
- `steam_sqlite.py`
- `templates/index.html`
- `static/app.js`
- `pyproject.toml`

We also inspected the SQLite schema for `steam_games_reviews_25.sqlite`.

### What the Flask app does

The Flask app creates one `GameSearchEngine` when the application starts:

```python
search_engine = create_search_engine()
```

The frontend sends a POST request to:

```text
/api/search
```

with JSON like:

```json
{"query": "I want a cozy card game with simple mechanics"}
```

The backend calls:

```python
search_engine.search(query)
```

and returns the result as JSON.

### API contract we must preserve

The frontend expects:

- `payload.answer`
- `payload.matches`
- `payload.meta.indexed_games`

Each match is expected to contain fields such as:

- `name`
- `score`
- `short_description`
- `genres`
- `tags`
- `release_date`
- `header_image`
- `store_page`
- `platforms`

This means we can improve the recommender internally, but `search()` should keep returning the same overall shape.

### Database tables

The database has two main tables:

- `games`: 39,176 rows
- `reviews`: 7,679,845 rows

The `games` table contains useful metadata:

- title
- short description
- about/detailed descriptions
- release date
- price
- platforms
- developers and publishers
- categories
- genres
- tags
- positive/negative review counts
- recommendations

The `reviews` table contains individual Steam reviews:

- review text
- voted up/down
- votes received
- timestamps
- Steam Deck and early access flags

There is an index on `reviews.appid`, which means we can efficiently fetch reviews for a specific game after we already know the candidate games.

### Important design lesson

The metadata table is small enough to load into memory for a class project. Around 39k games is manageable.

The reviews table is much larger. Loading 7.7 million reviews at Flask startup would make the app slow and memory-heavy. A better first implementation is:

1. Use game metadata for initial retrieval.
2. Retrieve only a small number of candidate games.
3. Optionally fetch reviews only for those candidates later.

### Current dependencies

`pyproject.toml` already includes:

- `flask`
- `ollama`
- `rank-bm25`

This is useful because `rank-bm25` lets us build a real keyword-based retriever without adding a heavy vector database yet, and `ollama` can be used later for local LLM answer generation.

### Part 1 conclusion

The safest next step is to build a better text representation for each game using the metadata already loaded by `steam_sqlite.py`. Once every game has good searchable text, we can replace random retrieval with BM25 keyword retrieval.

## Part 2 - Build a Searchable Text Representation

### What we changed

We added a `searchable_text` property to `GameRecord` in `recommender.py`.

This property combines important metadata fields into one clean text document per game:

- game name
- short description
- about-the-game text
- detailed description
- genres
- categories
- tags
- developers
- publishers

We also added helper methods:

- `_stringify_list()`
- `_stringify_tags()`
- `_clean_text()`

### Why this matters

Retrieval algorithms need text to search over. The original database has many separate columns, but a retriever such as BM25 does not automatically know that `genres_json`, `tags_json`, and `short_description` all describe the same game.

So we create one combined document per game.

For example, instead of searching only:

```text
Counter-Strike
```

we search over a richer document containing:

```text
Counter-Strike Counter-Strike Counter-Strike
Play the world's number 1 online action game...
Action
Multi-player PvP Online PvP
Action FPS Multiplayer Shooter Classic Team-Based ...
Valve
```

This gives the retrieval system more chances to match a user query such as:

```text
competitive tactical multiplayer shooter
```

### Why we repeat some fields

The game name, genres, and tags are high-signal fields. If the user says "cozy farming game" and a game has the tag "Farming", that tag is probably more important than a random word from the long description.

For keyword retrieval, repeated terms can increase the score. This is a simple way to give more weight to important fields without building a complex ranking model.

### Why we clean the text

Some Steam descriptions contain HTML tags or escaped HTML entities. We clean the text by:

- converting HTML entities back to normal characters
- removing HTML tags
- collapsing repeated whitespace

This makes the retrieval text easier to tokenize and compare.

### Verification

We instantiated the search engine and printed the first game's searchable text.

Result:

- 5,000 records currently load because `MAX_GAMES = 5000`
- the first loaded game is `Counter-Strike`
- its searchable text includes title, descriptions, genres, categories, and tags
- the text is readable and not raw JSON or raw HTML

### Part 2 conclusion

We still have random retrieval, but every game now has a useful text document ready for search. The next step is to tokenize these documents and build a BM25 index so the query can retrieve relevant games.

## Part 3 - Replace Random Retrieval with BM25

### What we changed

We replaced random candidate retrieval in `recommender.py` with BM25 keyword retrieval.

The implementation now:

1. Builds a tokenized corpus when `GameSearchEngine` starts.
2. Creates a `BM25Okapi` index over each game's `searchable_text`.
3. Tokenizes the user query.
4. Scores every game with BM25.
5. Retrieves the top candidate games instead of random games.
6. Ranks the returned matches by their BM25 scores.

The app metadata now reports:

```text
retrieval_mode = bm25-metadata
```

### What BM25 means

BM25 is a classic information retrieval algorithm. It is often used in search engines.

The intuition:

- A game should score higher if it contains query words.
- Rare query words are more important than common words.
- A document should not get unlimited extra credit just because it repeats a word many times.
- Very long documents are normalized so they do not always dominate short documents.

For example, in the query:

```text
story rich detective mystery game
```

words like `detective` and `mystery` are more specific than `game`, so they help identify relevant titles.

### Why this is better than random retrieval

Before this step, the same query could return any random games. The system did not actually use the user's request.

Now the query affects the candidate set. If the user asks for:

```text
turn based fantasy strategy game
```

the system searches for games whose metadata contains terms like:

- turn
- based
- fantasy
- strategy

This is the first real recommender behavior.

### Verification queries

We tested five fixed queries.

#### Query: cozy farming game with crafting

Top examples:

- `Farm for your Life`
- `Age of Survival`
- `Vantage: Primitive Survival Game`
- `Barter Empire`
- `Creativerse`

Judgment: mixed but much better than random. The top result is clearly relevant, but survival/crafting games also appear because BM25 matches `crafting` strongly.

#### Query: competitive tactical multiplayer shooter

Top examples:

- `GoD Factory: Wingmen`
- `Altitude`
- `Counter-Strike: Condition Zero`
- `Swarm Arena`
- `Counter-Strike: Source`

Judgment: mixed. BM25 finds shooters and multiplayer games, but not all top results match the full intent. This shows the need for better ranking in Part 4.

#### Query: story rich detective mystery game

Top examples:

- `Jenny LeClue - Detectivu`
- `The Testament of Sherlock Holmes`
- `Nancy Drew: Secrets Can Kill REMASTERED`
- `Enigmatis 2: The Mists of Ravenwood`
- `9 Clues: The Secret of Serpent Creek`

Judgment: good. The matches are strongly related to detective and mystery games.

#### Query: turn based fantasy strategy game

Top examples:

- `Etherlords`
- `DICETINY: The Lord of the Dice`
- `Age of Wonders`
- `Fantasy Wars`
- `Etherlords II`

Judgment: good. The matches are mostly strategy, fantasy, RPG, or turn-based games.

#### Query: relaxing puzzle game for short sessions

Top examples:

- `Race The Sun`
- `Hexcells`
- `Hexcells Plus`
- `Blueberry Garden`
- `The Old Tree`

Judgment: mostly good. Several puzzle and short-session games appear, but the first result may be influenced by descriptive wording rather than genre fit.

### Important limitation

BM25 only matches words. It does not deeply understand meaning.

For example:

- `cozy` and `relaxing` are related, but BM25 treats them as different words.
- `soulslike` and `difficult action RPG` are related, but BM25 may not connect them unless those exact terms appear.
- A broad word like `multiplayer` can dominate even when the user asks for a specific kind of multiplayer game.

This is why embedding search or LLM reranking can improve the system later.

### Part 3 conclusion

The recommender now has a real retrieval step. It uses the user query to find relevant candidate games from Steam metadata. The next step is Part 4: improve ranking so the top 5 recommendations better match the full intent of the query, not just individual matching words.

## Part 4 - Improve Ranking with Metadata and Quality Signals

### What we changed

We changed `rank_candidates()` so the final top 5 are no longer ranked by raw BM25 alone.

The system now computes a combined score from:

- normalized BM25 score
- tag overlap with the query
- genre overlap with the query
- category overlap with the query
- player reception quality
- explicit constraint matching, such as `free`, `windows`, `mac`, or `linux`

We also updated `steam_sqlite.py` to load extra game-level quality fields:

- `positive`
- `negative`
- `recommendations`
- `metacritic_score`

### Why raw BM25 was not enough

BM25 is good at finding candidates, but the highest BM25 score is not always the best recommendation.

For example, a game can score highly because it repeats one query word many times, even if it misses the user's full intent.

The query:

```text
competitive tactical multiplayer shooter
```

should prefer games that match several structured signals:

- `Shooter`
- `FPS`
- `Multiplayer`
- `Competitive`
- `Tactical`
- `PvP`

Raw word matching may find some of these, but metadata overlap makes this preference more explicit.

### Combined scoring idea

The final score is a weighted sum:

```text
final_score =
    BM25 relevance
  + tag match
  + genre match
  + category match
  + quality signal
  + explicit constraint match
```

In the implementation, BM25 still has the largest weight because it is our main retrieval signal. Metadata and quality refine the ordering.

### Quality score idea

We use `positive`, `negative`, and `recommendations` to compute a small quality signal.

The intuition:

- A game with many positive reviews should get a small boost.
- A game with only a few reviews should not get too much confidence.
- A game with many recommendations has stronger evidence of popularity.

This does not dominate the ranking. It is only a small tie-breaker, because relevance to the query is more important than general popularity.

### Explicit constraints

Some query words are constraints, not just preferences.

Examples:

```text
free multiplayer shooter
linux strategy game
```

If the user says `free`, a paid game should be penalized. If the user says `linux`, a Linux-supported game should receive a boost.

We added a small constraint bonus and a penalty for paid games when the query explicitly contains `free`.

### Verification queries after reranking

#### Query: cozy farming game with crafting

Top examples:

- `Farm for your Life`
- `Age of Survival`
- `Vantage: Primitive Survival Game`
- `Creativerse`
- `Farming Simulator 2011`

Judgment: still mixed but improved. Farming/crafting games are present. The limitation is that `crafting` still pulls survival crafting games, which is expected for keyword-based retrieval.

#### Query: competitive tactical multiplayer shooter

Top examples:

- `Counter-Strike: Source`
- `Counter-Strike 2`
- `Tom Clancy's Rainbow Six Siege`
- `Counter-Strike: Condition Zero`
- `Counter-Strike`

Judgment: good. The ranking now strongly favors FPS, shooter, multiplayer, competitive, and tactical games.

#### Query: story rich detective mystery game

Top examples:

- `Sherlock Holmes: The Devil's Daughter`
- `D4: Dark Dreams Don't Die -Season One-`
- `Nancy Drew: Secret of the Scarlet Hand`
- `Nancy Drew: Ghost Dogs of Moon Lake`
- `Sherlock Holmes: Crimes and Punishments`

Judgment: good. The results align well with detective, mystery, and story-rich intent.

#### Query: turn based fantasy strategy game

Top examples:

- `Etherlords`
- `Fantasy Wars`
- `Blood Bowl - Legendary Edition`
- `Heroes of Might & Magic V`
- `Blood Bowl 2`

Judgment: good. The games mostly match strategy, fantasy, turn-based, or board-game style tactics.

#### Query: relaxing puzzle game for short sessions

Top examples:

- `Hexcells`
- `Hexcells Plus`
- `Hook`
- `Blueberry Garden`
- `Race The Sun`

Judgment: improved. `Hook` moved up because it has strong `Puzzle` and `Relaxing` tags.

#### Query: free multiplayer shooter for windows

Top examples:

- `Tom Clancy's Rainbow Six Siege`
- `Champions of Regnum`
- `War Thunder`
- `Unturned`
- `Grand Theft Auto: Episodes from Liberty City`

Judgment: better for the `free` constraint. Some games are not perfect shooter matches, but free games are now preferred over paid games when the query explicitly asks for free.

### Part 4 conclusion

The recommender now has two real stages:

1. BM25 retrieves a candidate set.
2. A combined ranking function reranks candidates using text relevance, metadata overlap, quality, and constraints.

The next step is Part 5: replace the canned answer with a grounded recommendation response. That can be done either with a local Ollama LLM if available, or with a deterministic fallback answer generated from the ranked metadata.

## Part 5 - Grounded Answer Generation with Ollama

### Model comparison plan

We checked current Ollama model pages and chose three models to compare later:

| Tier | Model | Listed size | Context window | Purpose |
| --- | --- | ---: | ---: | --- |
| Lower | `llama3.1:8b` | 4.9GB | 128K | Fast baseline |
| Middle | `gemma4:e4b` | 9.6GB | 128K | Strong practical local model |
| Higher | `qwen3:14b` | 9.3GB | 40K | Stronger reasoning baseline that should still fit laptop use |

We start with the lower model:

```powershell
ollama pull llama3.1:8b
```

The model can be changed without editing code:

```powershell
$env:RAGLOOKER_OLLAMA_MODEL="gemma4:e4b"
uv run app.py
```

### What we changed

We replaced the canned answer in `generate_answer()` with an Ollama-based generation step.

The recommender now:

1. Retrieves candidates with BM25.
2. Reranks them with the combined metadata score.
3. Builds a prompt containing only the top ranked candidate games.
4. Sends that prompt to a local Ollama model.
5. Returns the LLM's recommendation answer.
6. Falls back to a deterministic metadata answer if Ollama is unavailable.

### Configuration

The default model is:

```text
llama3.1:8b
```

The app reads these environment variables:

```text
RAGLOOKER_OLLAMA_MODEL
RAGLOOKER_OLLAMA_TIMEOUT_SECONDS
```

This lets us compare models later by changing only the environment variable.

### Why this is RAG

The LLM does not search the full Steam database directly. Instead, our retrieval system gives it a small grounded context:

```text
User query
    -> BM25 candidate retrieval
    -> metadata reranking
    -> prompt with top candidate games
    -> LLM answer
```

This is Retrieval-Augmented Generation.

The retrieval part controls what evidence the LLM sees. The generation part turns that evidence into a readable answer.

### Prompt design

The prompt includes, for each candidate:

- name
- final score
- genres
- tags
- price
- release date
- platforms
- short description

The system message tells the model:

```text
Use only the candidate games provided by the application.
Do not invent games, prices, tags, or facts.
```

This is important because recommendation answers should be grounded in retrieved data, not in the LLM's memory.

### Fallback design

If Ollama is not running, the model is missing, or the response is empty, the app still returns a useful answer.

The deterministic fallback:

- names the strongest match
- lists the ranked games
- includes scores
- explains each match using genres or tags

This keeps the Flask app usable even before the local model is installed.

### Verification

We tested the fallback path with a deliberately missing model:

```powershell
$env:RAGLOOKER_OLLAMA_MODEL='missing-model-for-fallback-test'
```

The app returned:

- normal `matches`
- a deterministic answer
- metadata showing `generation_mode = fallback: ResponseError`

Example for:

```text
story rich detective mystery game
```

Top matches included:

- `Sherlock Holmes: The Devil's Daughter`
- `D4: Dark Dreams Don't Die -Season One-`
- `Nancy Drew: Secret of the Scarlet Hand`
- `Nancy Drew: Ghost Dogs of Moon Lake`
- `Sherlock Holmes: Crimes and Punishments`

### Part 5 status

The code is ready for Ollama generation. Once `llama3.1:8b` finishes downloading, we can run the same query again and compare:

- fallback answer
- `llama3.1:8b` answer
- later `gemma4:e4b` answer
- later `qwen3:14b` answer

### Model plan update

We originally considered `gemma4:26b` as the high-tier comparison model. We lowered that requirement because its listed size is 18GB, which may be uncomfortable on a laptop workflow and could cause slow CPU/RAM offload.

The updated high-tier model is:

```text
qwen3:14b
```

This keeps the comparison realistic:

- `llama3.1:8b` for fast baseline generation
- `gemma4:e4b` for newer Gemma 4 generation
- `qwen3:14b` for a stronger reasoning-oriented comparison without jumping to an 18GB model

### First Ollama test

After pulling `llama3.1:8b`, we tested:

```text
story rich detective mystery game
```

The metadata showed:

```text
generation_mode = ollama:llama3.1:8b
```

The LLM recommended from the retrieved candidate list:

- `Sherlock Holmes: The Devil's Daughter`
- `D4: Dark Dreams Don't Die -Season One-`
- `Sherlock Holmes: Crimes and Punishments`
- `Nancy Drew: Secret of the Scarlet Hand`

This is a good sign because the model did not invent unrelated games. It used the retrieved candidates and explained why they match the query.

### Model comparison criteria

When we compare models later, we should use the same fixed queries and record:

- response time
- whether the answer only uses retrieved candidates
- whether the best match is reasonable
- whether the explanation uses actual metadata evidence
- whether the model admits partial matches
- whether the answer is concise enough for the web app

## Part 6 - End-to-End Evaluation and Flask API Check

### What we added

We added `evaluate_recommender.py`.

This script runs the same fixed evaluation queries through the full recommender pipeline and writes:

```text
evaluation_results.md
```

For each query, it records:

- response time
- retrieval mode
- generation mode
- top matches
- LLM answer
- manual judgment placeholders

### Why this matters

Recommendation quality cannot be checked only with unit tests. The code can be correct while the recommendations are poor.

The evaluation script gives us a repeatable way to compare:

- retrieval quality
- reranking quality
- answer quality
- model speed
- grounding behavior

This will be especially useful when comparing:

- `llama3.1:8b`
- `gemma4:e4b`
- `qwen3:14b`

### First evaluation run

We ran:

```powershell
$env:RAGLOOKER_OLLAMA_MODEL='llama3.1:8b'
$env:RAGLOOKER_OLLAMA_TIMEOUT_SECONDS='90'
uv run python evaluate_recommender.py
```

The script completed successfully and wrote `evaluation_results.md`.

Example timings with `llama3.1:8b`:

- `cozy farming game with crafting`: 6.70s
- `competitive tactical multiplayer shooter`: 4.42s
- `story rich detective mystery game`: 4.07s
- `turn based fantasy strategy game`: 3.76s
- `relaxing puzzle game for short sessions`: 2.73s
- `free multiplayer shooter for windows`: 3.18s

### Observed answer quality

The `llama3.1:8b` answers were generally grounded in the retrieved candidate list.

Good behavior:

- It used the retrieved games instead of inventing new titles.
- It explained recommendations with tags, genres, price, and descriptions.
- It sometimes identified partial or weak matches.

Example:

For:

```text
relaxing puzzle game for short sessions
```

the top matches were:

- `Hexcells`
- `Hexcells Plus`
- `Hook`
- `Blueberry Garden`
- `Race The Sun`

The answer correctly preferred `Hexcells` and `Hook`, while treating weaker candidates more cautiously.

### Flask API check

We started the Flask app on:

```text
http://127.0.0.1:5000
```

Then we sent a POST request to:

```text
/api/search
```

with:

```json
{"query": "relaxing puzzle game for short sessions"}
```

The API returned the expected JSON shape:

- `matches`
- `answer`
- `meta`

The metadata included:

```text
retrieval_mode = bm25-metadata
generation_mode = ollama:llama3.1:8b
ollama_model = llama3.1:8b
indexed_games = 5000
```

### Part 6 conclusion

The full pipeline now works from Flask API request to retrieved matches to Ollama-generated answer. The next useful step is to run the same evaluation script with `gemma4:e4b` and `qwen3:14b`, then compare speed and answer quality.

## Part 7 - Compare Ollama Models

### What we changed

We updated `evaluate_recommender.py` so evaluation output is model-specific.

Instead of always writing:

```text
evaluation_results.md
```

it now writes files like:

```text
evaluation_results_llama3.1_8b.md
evaluation_results_gemma4_e4b.md
evaluation_results_qwen3_14b.md
```

This prevents one model run from overwriting another model's results.

### Installed models

The local Ollama installation now has:

- `llama3.1:8b`
- `gemma4:e4b`
- `qwen3:14b`
- `phi3:latest`
- `qwen2.5:14b`
- `qwen2.5:7b-instruct`

Our comparison focuses on:

- `llama3.1:8b`
- `gemma4:e4b`
- `qwen3:14b`

### Important Ollama lesson

The first `gemma4:e4b` and `qwen3:14b` evaluation runs returned empty answer content and triggered the fallback.

This happened because some newer reasoning models can separate hidden thinking from final answer content. The app only needs the final user-facing answer, so we updated the Ollama call with:

```python
think=False
```

After that change, both models returned normal answer text.

### Timing comparison

We ran the same six fixed queries for each model.

#### `llama3.1:8b`

Response times:

- 3.03s
- 3.53s
- 3.82s
- 4.05s
- 2.95s
- 2.93s

Approximate average: 3.39s

#### `gemma4:e4b`

Response times:

- 10.51s
- 3.93s
- 3.80s
- 4.37s
- 2.45s
- 3.85s

Approximate average: 4.82s

The first query includes model warm-up/loading overhead. After that, it is close to `llama3.1:8b`.

#### `qwen3:14b`

Response times:

- 10.15s
- 7.17s
- 5.69s
- 6.27s
- 4.90s
- 6.27s

Approximate average: 6.74s

This is the slowest of the three, but still usable locally.

### Qualitative comparison

For:

```text
relaxing puzzle game for short sessions
```

all three models stayed grounded in the retrieved candidate list.

Observed behavior:

- `llama3.1:8b`: fastest and good enough, but sometimes more verbose.
- `gemma4:e4b`: concise and willing to choose a lower-ranked but semantically strong candidate, such as `Hook` for a relaxing short puzzle game.
- `qwen3:14b`: clearest structured explanation and best at labeling weak candidates as partial or poor fits.

### Current recommendation

For interactive development and fast demos:

```text
llama3.1:8b
```

For the best balance of quality and speed:

```text
gemma4:e4b
```

For the most careful explanations among the tested models:

```text
qwen3:14b
```

The code keeps the model configurable, so the final report can mention that multiple local Ollama models were tested and compared with the same evaluation script.

## Part 8 - Index the Full Games Table

### What we changed

The original starter code loaded only:

```python
MAX_GAMES = 5000
```

We changed this so the recommender loads all games by default.

The new environment variable is:

```text
RAGLOOKER_MAX_GAMES
```

Default behavior:

```text
RAGLOOKER_MAX_GAMES=all
```

This loads the full `games` table.

If we want a smaller development run later, we can still set:

```powershell
$env:RAGLOOKER_MAX_GAMES="5000"
```

### Why this matters

With only the first 5,000 games, the recommender misses many newer or more niche games. This can make recommendations look worse than the algorithm really is, because the right game may simply not be indexed.

Using the full metadata table gives the retrieval system access to all available game metadata.

### Implementation detail

We updated `steam_sqlite.py` so the SQL query only adds `LIMIT ?` when a numeric limit is provided.

This means:

- `limit = 5000` loads 5,000 games
- `limit = None` loads all games

### Benchmark

We tested full metadata indexing with:

```powershell
$env:RAGLOOKER_MAX_GAMES='all'
```

Results:

- indexed games: 39,175
- startup/indexing time: about 9.53s
- search time before LLM generation: about 0.07s to 0.09s per query

This is acceptable for the assignment and much better for recommendation coverage.

### Example result changes

For:

```text
cozy farming game with crafting
```

full indexing returned:

- `Ova Magica`
- `Kamaeru: A Frog Refuge`
- `Deiland: Pocket Planet`
- `Cattle Country`
- `Cozy Keep: Farm, Craft, Manage`

These are more modern/cozy-looking matches than the earlier 5,000-game subset.

For:

```text
competitive tactical multiplayer shooter
```

full indexing returned:

- `Counter-Strike: Source`
- `Counter-Strike 2`
- `Tactical Assault VR`
- `Tom Clancy's Rainbow Six Siege`
- `Insurgency: Sandstorm`

This is a strong result set.

### Part 8 conclusion

The recommender now uses the full game metadata table by default while keeping a configurable smaller limit for faster experiments. This improves candidate coverage without making search slow.

## Part 9 - Add Review Snippets to the LLM Context

### What we changed

We added selected Steam review snippets to the recommendation prompt.

The system still does not load all 7.7 million reviews at startup. Instead, it follows this order:

1. Retrieve candidates from game metadata.
2. Rerank candidates.
3. Take the final top matches.
4. Query SQLite for a few review snippets only for those app IDs.
5. Add those snippets to the LLM prompt.

This keeps startup and search practical while using player feedback in the generated answer.

### New configuration

The number of reviews per game is configurable:

```text
RAGLOOKER_REVIEWS_PER_GAME
```

Default:

```text
3
```

### What the review query does

The SQLite helper selects reviews by:

- matching only the final recommended app IDs
- requiring English-labeled reviews
- preferring positive reviews
- preferring higher weighted vote scores and more votes
- limiting snippets per game

We also added lightweight cleaning:

- remove very short snippets
- remove likely non-English snippets
- collapse whitespace
- truncate long snippets before sending them to the LLM

### Why reviews are added after ranking

The review table is very large. If we tried to use all reviews during retrieval, the app would become much slower and more memory-heavy.

By adding reviews after the top matches are known, we get the benefit of player feedback without paying the cost of indexing millions of reviews.

### Prompt impact

Each candidate block now includes:

```text
Selected positive review snippets: ...
```

The LLM can use these snippets to mention:

- whether players describe the game as cozy, grindy, tactical, polished, etc.
- whether a game is a partial fit
- common player praise or caveats

### Verification

We tested full indexing plus review-augmented generation with:

```powershell
$env:RAGLOOKER_MAX_GAMES='all'
$env:RAGLOOKER_OLLAMA_MODEL='qwen3:14b'
$env:RAGLOOKER_REVIEWS_PER_GAME='3'
```

For:

```text
cozy farming game with crafting
```

the system returned:

- `Ova Magica`
- `Kamaeru: A Frog Refuge`
- `Deiland: Pocket Planet`
- `Cattle Country`
- `Cozy Keep: Farm, Craft, Manage`

The Qwen answer used review-grounded details, such as cozy vibe, grinding caveats, and content limitations.

We also tested the fallback path with a missing model. The fallback still works and now uses a review snippet as evidence when available.

### Limitation

Review snippets can be noisy. Some Steam reviews are jokes, very short, mislabeled by language, or not useful for recommendation quality.

The current cleaning is intentionally lightweight. A stronger future version could:

- summarize many reviews per game offline
- classify reviews by themes
- separate praise and complaints
- use embeddings to retrieve review snippets relevant to the user's query

### Part 9 conclusion

The recommender is now grounded in both Steam metadata and selected player feedback. This makes the LLM answer more informative while keeping the system fast enough for the Flask app.

## Part 10 - Use Reviews in Candidate Retrieval

### Motivation

We noticed an important limitation in Part 9:

```text
metadata retrieval -> metadata reranking -> reviews only for explanation
```

This means reviews could explain the final recommendations, but they could not help decide which games became candidates.

That is not ideal because player reviews often describe the actual experience better than store metadata. For example, reviews may mention:

- cozy
- grindy
- relaxing
- repetitive
- tactical
- buggy
- short
- good with friends

These words may not appear in the official game description or tags.

### What we changed

We added a second BM25 index over per-game review documents.

For each indexed game, the system now builds a compact review document from up to:

```text
30 reviews per game
```

Then retrieval combines:

```text
metadata BM25 score + review BM25 score
```

Default weights:

```text
metadata retrieval weight = 0.7
review retrieval weight = 0.3
```

### New configuration

Review retrieval can be configured with:

```text
RAGLOOKER_ENABLE_REVIEW_RETRIEVAL
RAGLOOKER_REVIEW_INDEX_REVIEWS_PER_GAME
RAGLOOKER_METADATA_RETRIEVAL_WEIGHT
RAGLOOKER_REVIEW_RETRIEVAL_WEIGHT
```

Examples:

```powershell
$env:RAGLOOKER_ENABLE_REVIEW_RETRIEVAL="1"
$env:RAGLOOKER_REVIEW_INDEX_REVIEWS_PER_GAME="30"
$env:RAGLOOKER_METADATA_RETRIEVAL_WEIGHT="0.7"
$env:RAGLOOKER_REVIEW_RETRIEVAL_WEIGHT="0.3"
```

To disable review retrieval and use metadata-only retrieval:

```powershell
$env:RAGLOOKER_ENABLE_REVIEW_RETRIEVAL="0"
```

This is useful for experiments and for writing the report.

### Caching

Building review documents from the full review table is expensive, so we added a cache under:

```text
.cache/
```

The cache stores per-game review documents for a specific configuration, such as:

```text
all games, 30 reviews per game
```

This avoids repeatedly querying millions of review rows.

### Benchmark: 5,000 games with 30 reviews per game

First run:

- indexed games: 5,000
- games with review documents: 4,994
- startup/indexing time: about 21-27s
- search time: about 0.03-0.06s

Second run using cache:

- startup/indexing time: about 7.10s

### Benchmark: all games with 30 reviews per game

First run:

- indexed games: 39,175
- games with review documents: 39,163
- startup/indexing time: about 173.74s
- search time: about 0.22-0.23s

Second run using cache:

- startup/indexing time: about 59.50s

This is usable for an experiment, but heavy for quick interactive development.

### Candidate changes with review retrieval

For:

```text
cozy farming game with crafting
```

hybrid retrieval returned:

- `Ova Magica`
- `Deiland: Pocket Planet`
- `Cozy Keep: Farm, Craft, Manage`
- `Cattle Country`
- `Kamaeru: A Frog Refuge`

For:

```text
competitive tactical multiplayer shooter
```

hybrid retrieval returned:

- `Tactical Assault VR`
- `Counter-Strike: Source`
- `Counter-Strike: Condition Zero`
- `DEPLOYMENT`
- `Counter-Strike`

This shows that review retrieval can change the candidate set, not just the explanation.

### Important tradeoff

Review retrieval improves conceptual quality because player language influences candidates.

But it also increases startup cost, especially with:

```text
all games x 30 reviews per game
```

For report experiments, this is useful because we can compare:

- 5,000 games vs all games
- metadata-only vs metadata+reviews
- 10 reviews per game vs 30 reviews per game
- different metadata/review retrieval weights

### Part 10 conclusion

The recommender now has a proper hybrid retrieval stage. Reviews are no longer used only after the fact; they can influence which games are considered as candidates. The cost is higher indexing time, so the system keeps this behavior configurable.

## Part 11 - LLM-Assisted Reranking and Temperature Grounding Test

### What we changed

We added an optional LLM-assisted reranker.

The default deterministic ranking still exists, but the app can now ask the local Ollama model to adjust the final ordering of candidates.

New configuration:

```powershell
$env:RAGLOOKER_ENABLE_LLM_RERANK="1"
$env:RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT="12"
```

The reranker receives a compact candidate list and returns strict JSON:

```json
{"ranked_app_ids": ["123", "456"], "reason": "brief"}
```

If the LLM fails, returns invalid JSON, or Ollama is down, the system falls back to deterministic ranking.

### Why this helps

BM25 and metadata scoring can overvalue individual keywords.

For example:

```text
cozy farming game with crafting
```

can retrieve survival crafting games because they strongly match `crafting`, even if they are not very cozy.

An LLM reranker can look at the full candidate context and better judge the user's intent.

### Temperature configuration

We also made the LLM temperature configurable:

```powershell
$env:RAGLOOKER_OLLAMA_TEMPERATURE="0.3"
```

General interpretation:

- `0.1`: more deterministic
- `0.3`: grounded default
- `0.8`: more varied, higher hallucination risk

### LLM reranker verification

We tested:

```powershell
$env:RAGLOOKER_MAX_GAMES="5000"
$env:RAGLOOKER_ENABLE_REVIEW_RETRIEVAL="0"
$env:RAGLOOKER_ENABLE_LLM_RERANK="1"
$env:RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT="10"
$env:RAGLOOKER_OLLAMA_MODEL="qwen3:14b"
$env:RAGLOOKER_OLLAMA_TEMPERATURE="0.2"
```

The metadata confirmed:

```text
ranking_mode = llm:qwen3:14b
generation_mode = ollama:qwen3:14b
```

This means both the reranking and final answer generation used the local LLM.

We also tested the failure path while Ollama was unavailable. The app correctly fell back to deterministic ranking and deterministic answer generation.

### Temperature grounding test

We added:

```text
temperature_grounding_test.py
```

This script runs the same queries at:

```text
0.1, 0.3, 0.8
```

and writes:

```text
temperature_grounding_qwen3_14b.md
```

The script checks whether the LLM recommends titles outside the returned candidate list. The detection is heuristic, so the file also includes manual judgment placeholders.

### Grounding test result

Test setup:

```powershell
$env:RAGLOOKER_MAX_GAMES="all"
$env:RAGLOOKER_ENABLE_REVIEW_RETRIEVAL="0"
$env:RAGLOOKER_ENABLE_LLM_RERANK="0"
$env:RAGLOOKER_OLLAMA_MODEL="qwen3:14b"
```

Queries:

- `cozy farming game with crafting and cute animals`
- `competitive tactical multiplayer shooter like Counter-Strike`
- `story rich detective mystery game with puzzles`

Result:

```text
temperature 0.1: no outside-candidate recommendations detected
temperature 0.3: no outside-candidate recommendations detected
temperature 0.8: no outside-candidate recommendations detected
```

This suggests the prompt instruction to use only retrieved candidates is effective for these test prompts, even at higher temperature. Manual review is still recommended because automatic hallucination detection is imperfect.

### Part 11 conclusion

The system can now compare:

- deterministic ranking
- LLM-assisted reranking
- different temperatures
- groundedness of generated recommendations

This gives strong material for the final report because it directly evaluates the tradeoff between quality, speed, determinism, and hallucination risk.

## Part 12 - Handle "Like X but Not Same Franchise" Queries

### Problem

The query:

```text
I want a game like call of duty but not from the same franchise
```

initially returned only Call of Duty games:

- `Call of Duty: Ghosts`
- `Call of Duty: Black Ops II`
- `Call of Duty: Black Ops III`
- `Call of Duty: World at War`
- `Call of Duty: Modern Warfare 2`

The LLM correctly refused to recommend them because they violated the user constraint, but this still produced a bad user experience because retrieval had failed to include alternatives.

### Why it happened

BM25 strongly matched the exact phrase:

```text
call of duty
```

So the retrieval stage over-focused on franchise names instead of understanding the intent:

```text
first-person military shooter similar to Call of Duty, but not Call of Duty
```

### What we changed

We added two lightweight query-handling rules:

1. Query expansion for `Call of Duty`

The query is expanded with related shooter intent terms:

```text
first person shooter, FPS, military, modern warfare, tactical, multiplayer, PvP, gunplay
```

2. Franchise exclusion

If the user says:

```text
not from the same franchise
```

and the query mentions `Call of Duty`, we exclude candidate games whose title contains:

```text
Call of Duty
```

We also retrieve from a larger temporary pool before filtering, so removing excluded titles still leaves enough alternatives.

### Verification

After the fix, the same query returned:

- `Battlefield 2042`
- `Beyond The Wire`
- `BattleBit Remastered`
- `Hell Let Loose`
- `Arma 3`

The Qwen answer recommended `Battlefield 2042` as the closest match and mentioned other non-Call-of-Duty alternatives.

### Part 12 conclusion

This fix shows why recommender systems need constraint handling in addition to similarity search. "Like X" and "not X" are different requirements, and the retrieval stage must respect both before the LLM sees candidates.

## Part 13 - LLM Query Planning Before Retrieval

### Motivation

The Part 12 fix worked, but it was too manual. It knew specifically about:

```text
Call of Duty
```

A better general approach is to ask an LLM to rewrite user requests into a retrieval-friendly plan.

For example:

```text
I want a game like call of duty but not from the same franchise
```

should become:

```text
search for: first-person shooter, military, multiplayer, fast-paced gunplay
exclude titles/franchises: call of duty
```

### What we changed

We added an optional LLM query planning step before BM25 retrieval.

New configuration:

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="1"
```

The query planner returns strict JSON:

```json
{
  "search_query": "expanded retrieval text",
  "excluded_title_terms": ["franchise or title to exclude"],
  "positive_terms": ["important desired concepts"],
  "negative_terms": ["concepts to avoid"]
}
```

The system then retrieves candidates using `search_query` and filters titles matching `excluded_title_terms`.

### Fallback behavior

If Ollama is unavailable or the query planner returns invalid JSON, the system falls back to the deterministic query plan. The older Call-of-Duty-specific rule remains as a fallback, not as the main solution.

### Verification

We tested:

```text
I want a game like call of duty but not from the same franchise
```

with:

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="1"
$env:RAGLOOKER_ENABLE_LLM_RERANK="1"
$env:RAGLOOKER_OLLAMA_MODEL="qwen3:14b"
```

The LLM query planner produced:

```json
{
  "search_query": "first-person shooter, multiplayer combat, intense action, military theme, fast-paced gameplay, team-based objectives, realistic graphics, competitive modes, Steam platform",
  "excluded_title_terms": ["call of duty"],
  "positive_terms": ["first-person shooter", "multiplayer", "military", "realistic", "competitive"],
  "negative_terms": ["single-player campaign", "non-multiplayer", "non-military"]
}
```

The resulting matches were not from the Call of Duty franchise:

- `Military Conflict: Vietnam`
- `SPECTRE`
- `Battle Teams 2`
- `Counter-Strike 2`
- `Insurgency`

### Part 13 conclusion

The retrieval pipeline is now more general. Instead of only matching raw user words, the system can first translate the request into a RAG-friendly search plan with inclusion and exclusion constraints.

## Part 13b - Popularity-Aware Sports Retrieval

### Problem

The query:

```text
popular basketball game
```

should return a mainstream title such as:

```text
NBA 2K25
```

However, pure BM25 retrieval originally preferred games that repeated the word `basketball` more directly, such as indie or VR basketball games.

### Why it happened

The word `popular` is not a normal content word like `basketball` or `simulation`.

For popularity, the dataset gives better structured signals:

- `recommendations`
- `positive`
- `negative`
- total review/comment count, computed as `positive + negative`

This means popularity should be handled as a ranking signal, not only as a text-matching term.

### What we changed

We strengthened popularity-aware ranking:

- added an explicit `popularity_score()`
- boosted popularity when the query includes words such as `popular`, `famous`, `mainstream`, `known`, `big`, or `aaa`
- added structured basketball candidate injection from title/tags/genres
- promoted popular basketball candidates before the top-candidate cutoff
- added a basketball/NBA structured intent bonus

### Important bugfix

At first, `NBA 2K25` was still missing under LLM query planning.

The reason was subtle:

1. `NBA 2K25` appeared somewhere in the large BM25 pool.
2. The structured injection saw it was "already present" and did not promote it.
3. It was still too far down and got removed by the top-50 cutoff.

We fixed this by allowing structured candidates to be promoted even if they already appeared lower in the BM25 pool.

### Verification

With deterministic ranking:

```text
NBA 2K25
Freestyle 2: Street Basketball
NBA 2K26
Blacktop Hoops
All-In-One Sports VR
```

With LLM query planning and LLM reranking:

```text
NBA 2K25
Freestyle 2: Street Basketball
Blacktop Hoops
FIFA 22
Regular Human Basketball
```

The generated answer correctly selected `NBA 2K25` as the best overall match for a popular basketball game.

### Part 13b conclusion

Review/comment counts and recommendation counts are useful popularity features. Keyword matching alone is not enough for queries that ask for mainstream or popular games.

## Part 14 - Offline Structured Review Profiles

### Motivation

Raw reviews are noisy. They may include jokes, one-liners, non-English text, or comments that do not help recommendation.

Instead of feeding raw reviews directly into retrieval, we can summarize reviews into a structured profile:

```json
{
  "about": "what players say the game is about",
  "liked": ["things players liked"],
  "disliked": ["things players disliked"],
  "rag_text": "compact text suitable for retrieval"
}
```

This gives us cleaner review-based RAG text.

### What we added

We added:

```text
build_review_profiles.py
```

The script:

1. Loads games from SQLite.
2. Fetches cleaned reviews for each game.
3. Splits reviews into batches.
4. Asks Ollama to extract `about`, `liked`, and `disliked` themes per batch.
5. Asks Ollama to merge batch themes into one final profile.
6. Saves profiles to `.cache/`.
7. Supports resume behavior by skipping app IDs already present in the output file.

### Configuration

Useful environment variables:

```powershell
$env:RAGLOOKER_REVIEW_PROFILE_MAX_GAMES="100"
$env:RAGLOOKER_REVIEW_PROFILE_REVIEWS_PER_GAME="30"
$env:RAGLOOKER_REVIEW_PROFILE_BATCH_SIZE="10"
$env:RAGLOOKER_OLLAMA_MODEL="qwen3:14b"
$env:RAGLOOKER_OLLAMA_TEMPERATURE="0.2"
$env:RAGLOOKER_OLLAMA_TIMEOUT_SECONDS="240"
```

Run:

```powershell
uv run python build_review_profiles.py
```

### Smoke test

We tested a small run:

```powershell
$env:RAGLOOKER_REVIEW_PROFILE_MAX_GAMES="2"
$env:RAGLOOKER_REVIEW_PROFILE_REVIEWS_PER_GAME="6"
$env:RAGLOOKER_REVIEW_PROFILE_BATCH_SIZE="3"
$env:RAGLOOKER_OLLAMA_MODEL="qwen3:14b"
uv run python build_review_profiles.py
```

It produced:

```text
.cache/review_profiles_model-qwen3_14b_games-2_reviews-6.json
```

The generated profile for `Counter-Strike` included:

```text
about: skill-based competitive first-person shooter focused on aim, movement, map knowledge, and teamwork
liked: simple and raw gameplay, rewards practice, classic competitive FPS
disliked: grinding, graphics/audio limitations, difficulty
rag_text: classic skill-based FPS with intense rounds and competitive gameplay...
```

### Why this is useful for the report

This lets us compare review strategies:

1. No reviews.
2. Raw review snippets.
3. Per-game review documents.
4. Structured review profiles.

The structured profile approach is likely the cleanest conceptually, but it costs more because it requires an offline LLM preprocessing step.

### Part 14 conclusion

We now have a script that converts noisy raw Steam reviews into compact structured review profiles. The next possible step is to plug these cached `rag_text` profiles into the recommender as the review retrieval document instead of concatenated raw reviews.

## Part 15 - Review Metadata Signals Without Reading Review Text

### Motivation

We wanted useful information from reviews without reading or summarizing the review text.

This is important for performance because text summarization with an LLM is expensive, but numeric review metadata can be aggregated with SQL.

### What we added

We added review-stat aggregation from the `reviews` table.

The recommender now derives:

- sampled review count
- sampled positive review count
- sampled negative review count
- sampled positive ratio
- sampled negative ratio
- total helpful votes
- average helpful votes
- average weighted vote score
- Steam purchase ratio
- received-for-free ratio
- early-access review ratio
- Steam Deck review ratio
- refund ratio
- recent review count
- recent positive count
- recent positive ratio

It also attaches global game-level counts from the `games` table:

- global positive count
- global negative count
- global review count
- recommendations

### Important data distinction

The `reviews` table contains up to the most recent 500 English reviews per game.

The `games` table contains larger global counters such as:

```text
positive
negative
recommendations
```

So we use both:

- `reviews` table for recent/sample behavior
- `games` table for global popularity

### New configuration

Review stats can be enabled or disabled:

```powershell
$env:RAGLOOKER_ENABLE_REVIEW_STATS="1"
```

Recent reception window:

```powershell
$env:RAGLOOKER_REVIEW_STATS_RECENT_DAYS="180"
```

Disable for faster startup:

```powershell
$env:RAGLOOKER_ENABLE_REVIEW_STATS="0"
```

### How it affects ranking

Popularity now uses:

- recommendations
- global review count
- sampled review count
- helpful vote count
- recent review count

Quality now uses:

- positive ratio
- recent positive ratio
- confidence from review volume
- refund penalty
- recommendations

This helps queries such as:

```text
popular basketball game
```

because `popular` should depend on review/comment volume and recommendations, not only text matching.

### Verification

For:

```text
popular basketball game
```

the system now returns:

- `NBA 2K25`
- `Freestyle 2: Street Basketball`
- `NBA 2K26`

Example attached stats for `NBA 2K25`:

```text
sampled review count: 500
sampled positive ratio: 0.692
recent positive ratio: 0.692
global positive count: 18,767
global negative count: 13,207
global review count: 31,974
recommendations: 30,580
refund ratio: 0.002
```

### Performance

First full aggregation over all games took around 85.78s.

After caching, startup with review stats enabled took around 31.95s.

This is much cheaper than LLM summarization, but still slower than metadata-only startup. For demos, we can disable it; for evaluation/report runs, it is useful.

### Part 15 conclusion

Review metadata gives us popularity, quality, recency, refund risk, and trust signals without reading the review text. This is a scalable middle ground between metadata-only retrieval and expensive LLM review summarization.

## Part 16 - Add Dense Embedding Retrieval

### Motivation

BM25 is word-based. It works well when the user and the game metadata use the same terms, but it struggles with semantic similarity.

Examples:

```text
football vs soccer
cozy vs relaxing
Call of Duty-like vs military multiplayer FPS
```

Embeddings help because they represent query and game text as vectors. Similar meanings can be close even when the exact words differ.

### What we added

We added optional dense embedding retrieval using Ollama embeddings.

Default embedding model:

```text
nomic-embed-text
```

We installed it with:

```powershell
ollama pull nomic-embed-text
```

We also made `numpy` an explicit dependency because vector similarity uses NumPy.

### New configuration

Embedding retrieval is optional:

```powershell
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="1"
$env:RAGLOOKER_EMBEDDING_MODEL="nomic-embed-text"
$env:RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT="0.12"
$env:RAGLOOKER_EMBEDDING_BATCH_SIZE="64"
```

Disable it:

```powershell
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="0"
```

### How it works

For each game, we build a compact embedding document:

```text
Title
Genres
Tags
Categories
Short description
```

Then we:

1. Embed all game documents.
2. Normalize the vectors.
3. Cache the matrix under `.cache/`.
4. Embed the user query.
5. Compute cosine similarity between the query vector and game vectors.
6. Combine embedding similarity with BM25 scores.

The retrieval score now can include:

```text
metadata BM25
review BM25
embedding similarity
```

### Why the embedding weight is modest

Embeddings are useful, but they can be broad. If they are weighted too heavily, they can overpower exact genre/tag matches.

For that reason, a good starting weight is:

```text
0.12
```

instead of something very high.

### Benchmark and test

With:

```powershell
$env:RAGLOOKER_MAX_GAMES="5000"
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="1"
$env:RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT="0.12"
```

first embedding build took about:

```text
160s
```

and produced:

```text
embedding matrix shape: 5000 x 768
```

Example results:

```text
football game
-> Gridiron Solitaire, FootLOL: Epic Soccer League, Axis Football 2015, Lords of Football, Front Office Football Seven

soccer game
-> FootLOL: Epic Soccer League, Soccer Rage, Natural Soccer, Soccertron, Adorables

football soccer team sports
-> FootLOL: Epic Soccer League, Soccer Rage, Lords of Football, Soccertron, Foosball - Street Edition
```

This shows that embeddings help semantic sports retrieval, while still preserving some distinction between American football and soccer depending on query wording.

### Tradeoff

Embeddings improve semantic retrieval but increase indexing cost.

For quick development:

```powershell
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="0"
```

For final quality experiments:

```powershell
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="1"
```

### Part 16 conclusion

The recommender now supports hybrid sparse+dense retrieval. BM25 handles exact keyword matches, while embeddings help with semantic similarity and synonym-like queries.

## Part 17 - FAISS Vector Search Backend

### Motivation

The first embedding implementation used NumPy:

```text
query_vector @ all_game_vectors
```

That works for this dataset, but FAISS is a more standard vector-search backend and is better if we scale to more vectors, such as separate metadata, review, and profile embeddings.

### What we changed

We installed:

```powershell
uv add faiss-cpu
```

Then we added an optional FAISS backend for embedding retrieval.

New configuration:

```powershell
$env:RAGLOOKER_EMBEDDING_BACKEND="faiss"
```

Fallback:

```text
if FAISS is unavailable -> use NumPy vector search
```

### FAISS index

We use:

```python
faiss.IndexFlatIP
```

Because vectors are normalized, inner product is equivalent to cosine similarity.

### Verification

With:

```powershell
$env:RAGLOOKER_MAX_GAMES="5000"
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="1"
$env:RAGLOOKER_EMBEDDING_MODEL="nomic-embed-text"
$env:RAGLOOKER_EMBEDDING_BACKEND="faiss"
$env:RAGLOOKER_EMBEDDING_RETRIEVAL_WEIGHT="0.12"
```

the app loaded the cached embedding matrix:

```text
embedding matrix: 5000 x 768
FAISS active: true
startup with cached embeddings: about 8.31s
```

Example search times:

```text
football game: about 2.10s
soccer game: about 0.32s
football soccer team sports: about 0.33s
```

Example results:

```text
football game
-> Gridiron Solitaire, FootLOL, Lords of Football, Front Office Football Seven, Axis Football 2015

soccer game
-> FootLOL, Soccer Rage, Natural Soccer, Soccertron, Adorables
```

### Part 17 conclusion

The recommender now supports FAISS-backed dense retrieval. This gives us a standard vector database style component while preserving BM25 and deterministic fallbacks.

## Part 18 - Better User Intent With Sports Ontology

### Problem

Some queries were improving, but not consistently.

Example:

```text
popular basketball game -> should find NBA 2K
popular football game -> should find FIFA / EA SPORTS FC / eFootball
```

Basketball worked better because we had already added a structured basketball rule. Football still depended mostly on BM25 and the LLM query planner. That made it fragile, because the word `football` can mean global football/soccer or American football, and because canonical game series names like `EA SPORTS FC` may not appear in the user's query.

### Idea

We added a small intent layer between the raw query and the retrievers.

This is not replacing BM25, embeddings, or the LLM. It gives them a better starting point.

The new layer understands:

```text
basketball -> NBA 2K
football/soccer -> FIFA, EA SPORTS FC, eFootball
NFL/Madden -> American football
```

### What changed

1. Added `SPORT_INTENTS` to `recommender.py`.

This stores trigger words, matching terms, expansion text, and canonical title terms.

2. Generalized structured candidate injection.

Before:

```text
only basketball candidates were injected
```

Now:

```text
basketball, soccer/global football, and American football can inject likely candidates
```

3. Improved fallback query expansion.

For:

```text
popular football game
```

the fallback search query becomes:

```text
popular football game football soccer fifa ea sports fc efootball sports simulation team sports controller realistic licensed league multiplayer pvp e-sports
```

4. Improved the LLM query planner prompt.

The planner is now explicitly told:

```text
If the user only says football and does not mention NFL, Madden, or American football, treat it as soccer/global football.
```

It is also told to preserve canonical sports franchise names for popular sports queries.

5. Added structured ranking bonuses.

For soccer/global football, games with names like:

```text
FIFA
EA SPORTS FC
eFootball
```

get a bonus, especially when the user asks for something popular or mainstream.

### Verification

With LLM planning, LLM reranking, review retrieval, review stats, and embeddings disabled for a deterministic test:

```powershell
$env:RAGLOOKER_MAX_GAMES="all"
$env:RAGLOOKER_ENABLE_REVIEW_RETRIEVAL="0"
$env:RAGLOOKER_ENABLE_REVIEW_STATS="0"
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="0"
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="0"
$env:RAGLOOKER_ENABLE_LLM_RERANK="0"
```

Results:

```text
popular football game
-> FIFA 22
-> EA SPORTS FC 25
-> eFootball
-> EA SPORTS FC 26
-> FootLOL: Epic Soccer League

popular soccer game
-> FIFA 22
-> EA SPORTS FC 25
-> eFootball
-> EA SPORTS FC 26
-> Pro Soccer Online

popular basketball game
-> NBA 2K25
-> Freestyle 2: Street Basketball
-> NBA 2K26
-> Blacktop Hoops
-> All-In-One Sports VR
```

### Part 18 conclusion

The recommender now has a small domain-intent layer. This helps broad, ambiguous queries because the system can connect user language to known game categories and major franchises before retrieval and reranking happen.

## Part 19 - Blind Intent Evaluation for Vague Queries

### Problem

The recommender was improving on specific cases, but vague human queries still exposed a weakness:

```text
best sports game
relaxing game after work
scary game that is famous
something like Call of Duty but not Call of Duty
```

The system often retrieved niche games that matched words literally, but did not match what a human would usually expect.

### Where the problem comes from

The main issue is candidate generation in the RAG pipeline.

RAG has two important phases:

```text
retrieve candidates -> generate or rerank using those candidates
```

If retrieval does not include strong mainstream candidates, the LLM cannot reliably choose them later. The LLM can only rank or explain the games it receives.

So the failure is not only "the LLM is bad" or "BM25 is bad". The deeper issue is:

```text
vague intent is not being converted into the right candidate pool
```

### What we added

We added:

```text
blind_intent_eval.py
```

This script stores human-expected recommendation families before running the system.

For each test case it records:

- vague user query
- human expected titles or franchises
- system returned titles
- overlap hits
- query plan
- ranking mode

This makes testing more disciplined because we compare the system against expectations that were written before seeing its output.

### First blind run

Before the new fixes:

```text
best sports game -> partly worked, but still narrow
Call of Duty-like but not COD -> failed, returned COD titles
popular basketball -> worked
football most people know -> worked
relaxing after work -> failed, niche relaxing games
scary and famous -> failed, niche horror games
```

### What we changed after the blind run

1. Fixed franchise exclusion wording.

The system now understands:

```text
but not Call of Duty
not Call of Duty
not from the same franchise
```

2. Added broader category intents:

```text
general sports
military FPS
relaxing/cozy
horror/scary
```

3. Added canonical examples for those intents.

Examples:

```text
general sports -> FIFA, EA SPORTS FC, NBA 2K, Football Manager, eFootball, Madden, F1
military FPS -> Battlefield, Insurgency, Arma, Squad, Hell Let Loose, Counter-Strike
relaxing/cozy -> Stardew Valley, Unpacking, Dorfromantik, A Short Hike, PowerWash Simulator
horror/scary -> Resident Evil, Outlast, Dead by Daylight, Phasmophobia, Amnesia
```

4. Made the final ranking use the expanded intent tokens, not only the original query words.

This matters because a query like:

```text
something like Call of Duty but not Call of Duty
```

gets expanded into military FPS terms. The final ranking must know those terms too.

5. Prevented broad sports from leaking into specific sport queries.

For example:

```text
popular basketball game
```

should not inject FIFA or Madden just because the basketball expansion contains the word `sports`.

### Verification after fixes

Deterministic checks:

```text
something like Call of Duty but not Call of Duty
-> Counter-Strike: Condition Zero
-> Insurgency: Sandstorm
-> Counter-Strike
-> Counter-Strike: Source
-> Squad

a relaxing game I can play after work
-> PowerWash Simulator
-> Galactic Getaway: Build a Home for Pets
-> Stardew Valley
-> Dorfromantik
-> Virtual Cottage

a scary game that is actually famous
-> Content Warning
-> Dead by Daylight
-> Phasmophobia
-> Outlast
-> Resident Evil 4

a popular basketball game
-> NBA 2K25
-> NBA 2K26
-> Freestyle 2: Street Basketball
-> World Basketball Tycoon
-> Blacktop Hoops
```

Full Qwen planner/reranker blind run:

```text
best sports game people actually play
-> Madden NFL 25, Madden NFL 26, FIFA 22, NBA 2K25, EA SPORTS FC 25

something like Call of Duty but not Call of Duty
-> Insurgency: Sandstorm, Squad, Arma 3, Insurgency, Battlefield 2042

football game most people would know
-> EA SPORTS FC 25, FIFA 22, EA SPORTS FC 26, eFootball, New Star Manager

relaxing game after work
-> Dorfromantik, Aery, PowerWash Simulator, Milly's Meadow, Easy Breezy Drive

scary game that is actually famous
-> Outlast, Outlast 2, Phasmophobia, Amnesia, Five Nights at Freddy's
```

### Part 19 conclusion

The main system problem is not answer generation. It is retrieval under vague intent.

A better RAG system needs:

```text
raw user query
-> intent expansion
-> candidate generation from multiple signals
-> reranking
-> grounded answer generation
```

The blind evaluation script gives us a repeatable way to find these failures and compare improvements.

## Part 20 - Multi-Route Candidate Generation

### Motivation

The previous retrieval pipeline still behaved mostly like one candidate generator:

```text
BM25 / review / embedding score
-> top candidates
-> structured intent injection
-> reranking
```

This helped, but it still had a weakness. If BM25 produced 400 strong literal matches, a useful structured candidate with a low text score could still be pushed out of the final 50 candidates.

Example:

```text
a relaxing game I can play after work
```

BM25 can find many games that literally say relaxing or casual, while a human-expected game such as `Stardew Valley` may not rank high enough from the exact query words alone.

### Idea

Instead of one candidate list, we now use multiple candidate routes.

Current routes:

```text
text
structured_intent
popularity_category
```

Each route has a job:

- `text`: BM25/review/embedding hybrid retrieval
- `structured_intent`: games matching detected intent families
- `popularity_category`: popular games inside the relevant intent/category

Then we merge the routes.

### What changed

We added route constants:

```python
TEXT_ROUTE_POOL_SIZE
STRUCTURED_ROUTE_POOL_SIZE
POPULARITY_ROUTE_POOL_SIZE
NON_TEXT_ROUTE_PROTECTED_SIZE
```

We added route collection functions:

```python
collect_text_candidate_indexes()
collect_structured_candidate_indexes()
collect_popularity_candidate_indexes()
merge_candidate_routes()
```

We also added route diagnostics to the API metadata:

```json
"candidate_route_counts": {
  "text": 400,
  "structured_intent": 40,
  "popularity_category": 40
}
```

and:

```json
"candidate_routes": {
  "app_id": ["text", "structured_intent", "popularity_category"]
}
```

### Protected route slots

The key improvement is protected slots for non-text routes.

Without protected slots:

```text
structured-only candidates can be collected but still not survive into the final candidate pool
```

With protected slots:

```text
the top structured/popularity candidates are guaranteed to enter the final candidate pool
```

This makes the pipeline less dependent on BM25.

### Route agreement bonus

We added a small ranking bonus when a game appears through multiple routes.

The intuition:

```text
if text retrieval, structured intent, and popularity all point to the same game,
that game is probably safer than a game found by only one signal
```

The route bonus is small, so it supports relevance but does not fully dominate the score.

### Blind evaluation update

`blind_intent_eval.py` now saves route information for each returned title.

Example output:

```text
PowerWash Simulator: ['text', 'structured_intent']
Stardew Valley: ['structured_intent']
```

This helps diagnose why a game appeared.

### Verification

With deterministic settings:

```text
a relaxing game I can play after work
-> PowerWash Simulator
-> Virtual Cottage
-> Stardew Valley
-> Instant Farmer - Logic Puzzle
-> Galactic Getaway: Build a Home for Pets
```

The important improvement is that `Stardew Valley` now enters the final candidate pool through the structured route.

Full blind evaluation with `llama3.1:8b`:

```text
best sports game people actually play
-> NBA 2K25, Madden NFL 25, Madden NFL 26, NBA 2K26, FIFA 22

something like Call of Duty but not Call of Duty
-> Counter-Strike: Condition Zero, Insurgency: Sandstorm, Counter-Strike, Counter-Strike: Source, Squad

popular basketball game
-> NBA 2K25, NBA 2K26, Freestyle 2, Pinball FX Classic, Blacktop Hoops

football game most people would know
-> FIFA 22, EA SPORTS FC 25, eFootball, EA SPORTS FC 26, Head Goal: Soccer Online

relaxing game after work
-> PowerWash Simulator, Virtual Cottage, Stardew Valley, Instant Farmer, Galactic Getaway

scary game that is actually famous
-> Content Warning, Outlast, Dead by Daylight, Phasmophobia, Resident Evil 4
```

### Remaining weakness

The broad sports query still needs better diversity. It can over-rank multiple titles from the same sport family, such as two Madden games or two NBA 2K games.

The next improvement would be a diversity step:

```text
avoid too many games from the same franchise or sport family in the top 5
```

### Part 20 conclusion

The recommender now uses a real multi-route candidate generation pipeline. This is closer to a robust RAG system because retrieval no longer depends on a single score list. We can now see and debug which route found each candidate.

## Part 21 - LLM Title Suggestions as a Grounded Retrieval Route

### Motivation

A direct LLM often performs well on vague recommendation questions because it can use world knowledge.

Example:

```text
a relaxing game I can play after work
```

A direct LLM may naturally think of:

```text
Stardew Valley
Dorfromantik
PowerWash Simulator
Unpacking
A Short Hike
```

But our RAG pipeline previously used the query-planning LLM mostly to rewrite the query. It did not explicitly use the LLM's ability to suggest likely title/franchise terms.

### Important grounding rule

The query-planning LLM still does not make the final recommendation.

Instead, it now provides title/franchise lookup hints:

```json
"suggested_title_terms": ["stardew valley", "dorfromantik", "powerwash simulator"]
```

Then the recommender checks those terms against the local Steam database.

So the flow is:

```text
LLM suggests possible title/franchise terms
-> system validates them against local database titles
-> matched database games become candidates
-> reranker chooses final recommendations
```

This keeps the system grounded.

### What changed

We extended the query-plan schema:

```json
{
  "search_query": "...",
  "excluded_title_terms": [],
  "positive_terms": [],
  "negative_terms": [],
  "suggested_title_terms": []
}
```

We added a new candidate route:

```text
llm_title_suggestion
```

We added:

```python
collect_llm_title_suggestion_candidate_indexes()
suggested_title_terms()
```

The fallback planner also produces suggestions for known cases, so this route still works if the LLM planner is disabled or fails.

### Examples

For:

```text
something like Call of Duty but not Call of Duty
```

the fallback suggestions are:

```text
battlefield
insurgency
arma
squad
hell let loose
counter-strike
world war 3
```

For:

```text
a relaxing game I can play after work
```

the fallback suggestions are:

```text
powerwash simulator
unpacking
stardew valley
dorfromantik
a short hike
```

For:

```text
a scary game that is actually famous
```

the fallback suggestions are:

```text
phasmophobia
dead by daylight
amnesia
outlast
resident evil
```

### Verification

Deterministic targeted tests:

```text
a relaxing game I can play after work
-> PowerWash Simulator
-> Stardew Valley
-> Dorfromantik
-> Virtual Cottage
-> Instant Farmer - Logic Puzzle
```

Route evidence:

```text
PowerWash Simulator: ['text', 'llm_title_suggestion', 'structured_intent']
Stardew Valley: ['llm_title_suggestion', 'structured_intent']
Dorfromantik: ['llm_title_suggestion', 'structured_intent']
```

For:

```text
a scary game that is actually famous
```

the results included:

```text
Outlast
Dead by Daylight
Phasmophobia
Resident Evil 4
```

Full blind evaluation with `llama3.1:8b`:

```text
relaxing game after work
before: PowerWash Simulator, Virtual Cottage, Stardew Valley, Instant Farmer, Galactic Getaway
after:  PowerWash Simulator, Stardew Valley, Dorfromantik, Virtual Cottage, Instant Farmer
```

The expected-title hit count improved from 2 to 3 for the relaxing query.

### Part 21 conclusion

The query-planning LLM now contributes world-knowledge title hints without breaking grounding. This is a better use of the LLM than asking it only to rewrite keywords, because vague human requests often imply known title families that do not appear directly in the query.

## Part 22 - Speed Controls and Timing Diagnostics

### Motivation

After the recommender quality improved, the next issue was latency.

The expensive parts are the LLM calls:

```text
query planning LLM
LLM reranker
final answer LLM
```

The retrieval/ranking code itself is much faster than these calls.

### What we added

We added timing diagnostics to the search response metadata:

```json
"timing_seconds": {
  "llm_query_planning": 3.2094,
  "retrieve_candidates": 3.6004,
  "rank_candidates": 0.0013,
  "load_review_snippets": 0.0075,
  "generate_answer": 0.0001,
  "total_search": 3.6094
}
```

Timing diagnostics can be controlled with:

```powershell
$env:RAGLOOKER_ENABLE_TIMING_DIAGNOSTICS="1"
```

We also added a separate switch for final LLM answer generation:

```powershell
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
```

This is useful because the final answer is prose only. The recommendations themselves are already selected before that step.

### Why this matters

Previously, if final answer generation failed or timed out, the app waited and then used the deterministic fallback.

Now we can skip that call entirely:

```text
ranking still works
recommendations still appear
answer text uses deterministic fallback immediately
```

### Ollama client reuse

We also changed the search engine to reuse one Ollama client instead of creating a new client object for each LLM/embedding call.

This is a small cleanup compared with model generation time, but it avoids repeated setup overhead.

### Speed measurements

Configuration:

```powershell
$env:RAGLOOKER_MAX_GAMES="all"
$env:RAGLOOKER_ENABLE_REVIEW_RETRIEVAL="0"
$env:RAGLOOKER_ENABLE_REVIEW_STATS="0"
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="0"
$env:RAGLOOKER_OLLAMA_MODEL="llama3.1:8b"
```

#### Quality mode

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="1"
$env:RAGLOOKER_ENABLE_LLM_RERANK="1"
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
```

Observed per-query time:

```text
about 8-10 seconds
```

Most of the time came from:

```text
query planning LLM: about 3.2-3.5s
LLM reranker: about 3.9-6.0s
```

#### Faster mode

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="1"
$env:RAGLOOKER_ENABLE_LLM_RERANK="0"
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
```

Observed per-query time:

```text
about 3.6-3.8 seconds
```

Quality was mixed. Some queries stayed good, but vague relaxing queries became weaker without the LLM reranker.

#### Fastest mode

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="0"
$env:RAGLOOKER_ENABLE_LLM_RERANK="0"
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
```

Observed per-query time:

```text
about 0.7-0.8 seconds
```

Surprisingly, this stayed strong for several test queries because our fallback intent and title-suggestion routes now do a lot of useful work.

Example results:

```text
a relaxing game I can play after work
-> PowerWash Simulator, Stardew Valley, Dorfromantik, Virtual Cottage, Instant Farmer

something like Call of Duty but not Call of Duty
-> Counter-Strike: Condition Zero, Insurgency: Sandstorm, Counter-Strike, Counter-Strike: Source, Squad

a scary game that is actually famous
-> Outlast, Dead by Daylight, Content Warning, Phasmophobia, Resident Evil 4
```

### Recommendation

For interactive development:

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="0"
$env:RAGLOOKER_ENABLE_LLM_RERANK="0"
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
```

For final-quality testing:

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="1"
$env:RAGLOOKER_ENABLE_LLM_RERANK="1"
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
```

For a polished demo answer:

```powershell
$env:RAGLOOKER_ENABLE_LLM_ANSWER="1"
```

### Part 22 conclusion

We now have explicit speed/quality controls. The system can run very fast with deterministic retrieval and fallback intent expansion, or slower with LLM planning/reranking for higher-quality comparisons.

## Part 23 - Visible Route Evidence

### Motivation

We wanted to see which parts of the retrieval pipeline are actually helping.

The current candidate routes are:

```text
text
llm_title_suggestion
structured_intent
popularity_category
```

Before this step, route information existed in API metadata, but it was not visible enough in the app output or the LLM prompts.

### What changed

We now attach route evidence to each match:

```json
{
  "candidate_routes": ["text", "llm_title_suggestion", "structured_intent"],
  "route_evidence": "text retrieval, LLM title suggestion matched local DB, structured intent match"
}
```

This is included in:

- the JSON match payload
- the deterministic fallback answer
- the final LLM answer prompt
- the LLM reranker prompt
- the frontend match card

### Why this helps

Route evidence lets us inspect the system behavior directly.

Example:

```text
PowerWash Simulator
Routes: text retrieval, LLM title suggestion matched local DB, structured intent match
```

This means three independent retrieval signals supported the game.

Example:

```text
Stardew Valley
Routes: LLM title suggestion matched local DB, structured intent match
```

This means BM25 text did not strongly retrieve it, but the intent/title routes recovered it.

Example:

```text
Virtual Cottage
Routes: text retrieval
```

This means it came mostly from literal text matching.

### Verification

For:

```text
a relaxing game I can play after work
```

the deterministic output included:

```text
PowerWash Simulator: Routes: text retrieval, LLM title suggestion matched local DB, structured intent match
Stardew Valley: Routes: LLM title suggestion matched local DB, structured intent match
Dorfromantik: Routes: LLM title suggestion matched local DB, structured intent match
Virtual Cottage: Routes: text retrieval
Instant Farmer - Logic Puzzle: Routes: text retrieval
```

The API metadata also reported:

```json
{
  "text": 400,
  "llm_title_suggestion": 6,
  "structured_intent": 40,
  "popularity_category": 0
}
```

### Part 23 conclusion

We can now observe which route supports each recommendation. This gives us a better way to judge which pipeline component is effective for each query type.

## Part 24 - Rerank Candidate Count Timing Test

### Setup

We compared:

```text
RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT = 12
RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT = 20
RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT = 30
```

Configuration:

```powershell
$env:RAGLOOKER_MAX_GAMES="all"
$env:RAGLOOKER_ENABLE_REVIEW_RETRIEVAL="0"
$env:RAGLOOKER_ENABLE_REVIEW_STATS="0"
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="0"
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="1"
$env:RAGLOOKER_ENABLE_LLM_RERANK="1"
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
$env:RAGLOOKER_OLLAMA_MODEL="llama3.1:8b"
```

Test prompts:

```text
I want to feel like Kobe Bryant
I want to use my batmobile
movie related games
```

### Timing Summary

Average total query time:

```text
12 candidates: about 8.79s
20 candidates: about 9.88s
30 candidates: about 11.72s
```

Average LLM rerank time:

```text
12 candidates: about 4.94s
20 candidates: about 5.80s
30 candidates: about 7.62s
```

Average query-planning time stayed around:

```text
3.6-3.8s
```

### Reliability

With `llama3.1:8b`, larger rerank prompts caused failures for the Kobe query:

```text
20 candidates -> deterministic-fallback: JSONDecodeError
30 candidates -> deterministic-fallback: JSONDecodeError
```

This means the LLM did not return valid JSON for the reranker.

### Quality Observations

#### 12 candidates

```text
Kobe query -> basketball-related games, but not NBA 2K
Batmobile query -> mostly Need for Speed
Movie query -> interactive/cinematic games such as Late Shift and The Complex
```

#### 20 candidates

```text
Kobe query -> reranker JSON failed
Batmobile query -> improved with Mad Max and Just Cause 2
Movie query -> mixed, included A Short Hike incorrectly
```

#### 30 candidates

```text
Kobe query -> reranker JSON failed
Batmobile query -> mixed, included Need for Speed Payback and Just Cause 2
Movie query -> improved with UNCHARTED, Late Shift, The Complex, She Sees Red
```

### Lesson

More candidates does not automatically mean better recommendations.

For the small model:

```text
12 candidates = fastest and most stable
20 candidates = sometimes better, but less reliable
30 candidates = slower and can confuse the reranker
```

### Part 24 conclusion

For `llama3.1:8b`, `12` is still the best default. We should improve prompt planning and title suggestions for weak intents instead of simply increasing candidate count.

## Part 25 - Latent Reference Query Planning

### Motivation

We wanted prompt improvements that generalize instead of solving one query at a time.

Problem examples:

```text
I want to feel like Kobe Bryant
I want to use my batmobile
movie related games
```

These queries contain latent intent. The user does not directly say:

```text
NBA basketball game
Batman vehicle action game
licensed or cinematic movie game
```

but a human can infer those meanings.

### What changed

We extended the query planner schema.

The plan now can include:

```json
{
  "intent_type": "similar_to|popular_mainstream|mood|sport|licensed_or_cinematic|reference|constraint|general",
  "specificity": "specific|broad|vague",
  "needs_popularity": false,
  "needs_diversity": false,
  "referenced_entities": [],
  "implied_domains": [],
  "implied_experiences": [],
  "candidate_families": [],
  "suggested_title_terms": []
}
```

These fields are folded into the retrieval text, so they influence BM25 and candidate generation.

### Prompt Principle

The planner is now asked to use this general rule:

```text
If the query contains a famous person, athlete, team, fictional object, vehicle, movie, character, place, franchise, or cultural reference, infer the game-relevant domain and experience.
```

Examples:

```text
Kobe Bryant -> basketball, NBA-style career, NBA 2K
Batmobile -> Batman, Arkham, LEGO Batman, superhero driving/action
John Wick -> stylish gun action, Max Payne, SUPERHOT
Harry Potter -> wizard school, magic adventure, Hogwarts / LEGO Harry Potter
```

The examples are explicitly marked as examples only, so the model should not copy them unless the user query actually implies them.

### Guardrails

The first test showed that the small model can copy examples into unrelated queries.

For example, `movie related games` briefly produced a bad plan involving Kobe/sports.

We added generic guardrails:

1. Referenced entities must be supported by the user query.

Generic words such as:

```text
movie
games
sports
```

do not count as referenced entities.

2. If the query says movie/film but the planner returns a non-cinematic domain, we fall back to the deterministic movie interpretation.

3. Suggested sports titles are filtered by inferred sport domain.

Example:

```text
Kobe Bryant -> basketball
```

so suggestions such as `Madden NFL` or `FIFA` are removed.

4. Title matching is looser.

This lets:

```text
lego batman
```

match:

```text
LEGO® Batman™
```

### Verification

With LLM planning on, LLM reranking off:

```text
I want to feel like Kobe Bryant
-> NBA 2K25
-> NBA 2K26
-> Blacktop Hoops
-> World Basketball Tycoon
-> Pinball FX Classic
```

The plan included:

```json
"implied_domains": ["basketball", "sports"]
"suggested_title_terms": ["nba 2k"]
```

For:

```text
I want to use my batmobile
```

results included:

```text
LEGO Batman
Batman: Arkham Knight
Batman: Arkham Asylum
```

For:

```text
movie related games
```

results included:

```text
Late Shift
LEGO Jurassic World
LEGO Star Wars
The Complex
```

With LLM reranking on and 12 candidates:

```text
I want to feel like Kobe Bryant
-> NBA 2K25
-> NBA 2K26
-> Basketball Pro Management 2015
-> Pro Basketball Manager 2016
-> Draft Day Sports: Pro Basketball 2021

I want to use my batmobile
-> Batman: Arkham Origins
-> Batman: Arkham Knight
-> LEGO Batman 2
-> Batman: Arkham VR
-> Batman: Arkham City

movie related games
-> The Complex
-> Late Shift
-> She Sees Red
-> LEGO Star Wars
-> LEGO Jurassic World
```

### Part 25 conclusion

The planner now handles latent references more generally. This is a stronger prompt strategy than adding one-off fixes because it extracts what the reference means before retrieval happens.

## Part 26 - Report-Ready Blind Intent Evaluation

### Motivation

The recommender was working well enough that we needed a more systematic evaluation table.

The old `blind_intent_eval.py` was useful for debugging, but it only saved a simple JSON file. For the report, we need rows that explain:

```text
query
human interpretation
expected recommendation families
system top 5
route evidence
hit count
timing
failure notes
```

### What changed

We rewrote:

```text
blind_intent_eval.py
```

The script now includes 11 fixed blind-style cases:

- broad popular sports
- Call of Duty-like with franchise exclusion
- popular basketball
- football/soccer
- relaxing/cozy mood
- popular horror
- Kobe Bryant latent athlete reference
- Batmobile latent object reference
- movie-related games
- John Wick latent character reference
- Harry Potter latent franchise reference

Each case stores the human expected interpretation before the system runs.

### Output formats

Each run now saves:

```text
JSON
CSV
Markdown
```

Example output paths:

```text
.cache/blind_intent_eval_fast_deterministic_20260507_001109.json
.cache/blind_intent_eval_fast_deterministic_20260507_001109.csv
.cache/blind_intent_eval_fast_deterministic_20260507_001109.md

.cache/blind_intent_eval_llm_planning_rerank_12_20260507_001351.json
.cache/blind_intent_eval_llm_planning_rerank_12_20260507_001351.csv
.cache/blind_intent_eval_llm_planning_rerank_12_20260507_001351.md
```

The mode name comes from:

```powershell
$env:RAGLOOKER_EVAL_MODE_LABEL="fast_deterministic"
```

This lets us run the same test set under multiple pipeline configurations.

### Columns

The CSV and Markdown include:

```text
mode
category
query
human_interpretation
human_expected_without_system_output
system_titles
hits
hit_count
hit_rate
top1_hit
intent_type
specificity
referenced_entities
implied_domains
suggested_title_terms
candidate_route_counts
routes_by_title
ranking_mode
query_planning_mode
generation_mode
total_seconds
planning_seconds
rerank_seconds
failure_notes
```

### Fast deterministic baseline

Configuration:

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="0"
$env:RAGLOOKER_ENABLE_LLM_RERANK="0"
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
```

Summary:

```text
cases: 11
average hit rate: 0.581
average total seconds: 0.688
```

Strong cases:

```text
relaxing game after work -> PowerWash Simulator, Stardew Valley, Dorfromantik, Unpacking
popular horror -> Dead by Daylight, Phasmophobia, Outlast, Resident Evil
movie related games -> Late Shift, LEGO Jurassic World, LEGO Star Wars, The Complex
```

Observed weakness:

```text
broad sports and batmobile queries repeat too many games from the same family
John Wick query only weakly matches expected families
```

### LLM planning + rerank baseline

Configuration:

```powershell
$env:RAGLOOKER_ENABLE_LLM_QUERY_PLANNING="1"
$env:RAGLOOKER_ENABLE_LLM_RERANK="1"
$env:RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT="12"
$env:RAGLOOKER_ENABLE_LLM_ANSWER="0"
```

Summary:

```text
cases: 11
average hit rate: 0.528
average total seconds: 12.323
```

Strong cases:

```text
movie related games -> Late Shift, Death Come True, The Complex, LEGO Jurassic World, LEGO Star Wars
John Wick -> The Cleaner, SUPERHOT, Max Payne
Batmobile -> Batman Arkham / LEGO Batman results
```

Observed weakness:

```text
popular basketball missed NBA 2K in the final top 5
relaxing query became less aligned than deterministic mode
latency is much higher
```

### Lesson

LLM planning and reranking are not automatically better. They can help certain latent-reference cases, but they can also override strong deterministic candidates.

This supports the next planned improvement:

```text
diversity reranking
```

because repeated franchise/family variants are now clearly visible in the evaluation table.

### Part 26 conclusion

We now have a report-ready evaluation script. It gives us repeatable evidence for quality, route behavior, failure modes, and speed across pipeline configurations.

## Part 27 - Diversity Reranking With Yearly Franchise Rules

### Motivation

The evaluation showed a repeated-family problem.

Example before diversity:

```text
I want the best sports game people actually play
-> NBA 2K25
-> Madden NFL 25
-> Madden NFL 26
-> FIFA 22
-> NBA 2K26
```

These are relevant, but a broad query should not spend multiple top-5 slots on the same yearly family.

### Rule

We added this rule:

```text
For broad queries, prefer one representative per family.
For yearly franchises, the representative should be the latest version.
For theme/franchise groups, the representative should be the strongest scored/best candidate.
```

Examples:

```text
NBA 2K25 + NBA 2K26 -> NBA 2K26
Madden NFL 25 + Madden NFL 26 -> Madden NFL 26
EA SPORTS FC / FIFA -> latest EA football representative
```

For theme-style groups:

```text
Batman Arkham
Resident Evil
Max Payne
LEGO Harry Potter
```

the system prefers the strongest candidate unless diversity is requested.

### What changed

We added:

```python
YEARLY_FRANCHISE_FAMILIES
FRANCHISE_MARKERS
apply_diversity_if_needed()
apply_yearly_latest_preference()
family_key()
family_representative_key()
release_year()
```

### When diversity applies

Diversity applies when:

```json
"needs_diversity": true
```

or when fallback logic sees a broad category query such as:

```text
sports
movie games
broad games
```

It does not apply to specific queries like:

```text
I want to use my batmobile
```

because repeated Batman games are acceptable there.

### Yearly latest preference

Even when diversity is not applied, yearly franchises prefer the latest representative.

Example:

```text
a popular basketball game
-> NBA 2K26
```

instead of older NBA 2K versions.

### Verification

For:

```text
I want the best sports game people actually play
```

the result changed to:

```text
NBA 2K26
Madden NFL 26
EA SPORTS FC 26
eFootball
F1 25
```

This is more diverse and follows the yearly latest rule.

Fast deterministic evaluation after diversity:

```text
mode: fast_deterministic_diversity_latest
average total time: around 0.69s
```

The broad sports case improved:

```text
before hit count: 2
after hit count: 4
```

Saved outputs:

```text
.cache/blind_intent_eval_fast_deterministic_diversity_latest_20260507_002417.json
.cache/blind_intent_eval_fast_deterministic_diversity_latest_20260507_002417.csv
.cache/blind_intent_eval_fast_deterministic_diversity_latest_20260507_002417.md
```

### Part 27 conclusion

The recommender now has diversity-aware final selection. Broad queries get varied families, while yearly franchises use the latest representative.

### Part 27 update - Reranker Prompt For Latest Yearly Entries

We also added the yearly-franchise rule to the LLM reranker prompt.

The reranker now sees:

```text
series_family
is_yearly_or_seasonal_franchise
release_date
release_year
```

and receives this instruction:

```text
For yearly or seasonal franchises such as NBA 2K, Madden NFL, EA SPORTS FC/FIFA, F1, and Football Manager, prefer the latest release_year among candidates in the same series_family. For non-yearly theme/franchise families, prefer the strongest fit or best candidate rather than automatically choosing the newest.
```

We also tightened the deterministic post-rerank rule:

```text
once the latest yearly representative is selected, older entries from that same yearly family are skipped
```

Verification:

```text
a popular basketball game
-> NBA 2K26
-> Pinball FX Classic
-> Freestyle 2: Street Basketball
-> Wanba Warriors
-> Pinball FX Classic VR

I want the best sports game people actually play
-> NBA 2K26
-> Madden NFL 26
-> EA SPORTS FC 26
-> eFootball
-> F1 25
```

### Prompt refinement

We noticed that selecting the latest yearly representative can still leave weak filler games in the final list.

Example:

```text
a popular basketball game
-> NBA 2K26
-> Pinball FX Classic
-> Freestyle 2
```

The issue is not only "latest vs old". The reranker also needs to judge whether the remaining games genuinely match the requested sport or experience.

So we added this criterion to the LLM reranker prompt:

```text
After choosing the latest yearly representative, fill remaining slots only with games that genuinely match the user's requested sport, genre, theme, or experience. Do not include weak incidental matches such as pinball, parody, management, or unrelated games unless the user asked for that subtype.
```

This keeps the idea prompt-based instead of adding a strict manual filter.

## Part 28 - Move Diversity/Latest Decisions Back To The LLM Reranker

### Motivation

The deterministic diversity/latest rule caused an unwanted side effect.

Example:

```text
a popular basketball game
-> NBA 2K26
-> Pinball FX Classic
-> Freestyle 2
-> Wanba Warriors
-> Pinball FX Classic VR
```

This fixed the "latest NBA 2K" issue, but it let weak basketball-adjacent games fill the remaining slots. That is not the behavior we want.

### Decision

We removed deterministic post-ranking diversity/latest enforcement.

The ranking flow is now back to:

```text
retrieve candidates
-> deterministic score
-> optional LLM reranker over top 12
-> return final top 5
```

There is no deterministic family-diversity filter after reranking.

### What remains

The LLM reranker still receives:

```text
series_family
is_yearly_or_seasonal_franchise
release_date
release_year
route_evidence
```

and the prompt still tells it:

```text
For yearly or seasonal franchises such as NBA 2K, Madden NFL, EA SPORTS FC/FIFA, F1, and Football Manager, prefer the latest release_year among candidates in the same series_family.
```

It also tells the LLM:

```text
After choosing the latest yearly representative, fill remaining slots only with games that genuinely match the user's requested sport, genre, theme, or experience.
```

So the latest/adaptation idea now lives where we want it:

```text
inside the LLM choosing phase
```

not as a hard deterministic candidate filter.

### Verification

With LLM reranking disabled, the deterministic output is back to normal scoring:

```text
a popular basketball game
-> NBA 2K25
-> NBA 2K26
-> Pinball FX Classic
-> Freestyle 2: Street Basketball
-> Wanba Warriors
```

This confirms no deterministic latest/diversity enforcement is being applied.

### Part 28 conclusion

The system no longer enforces diversity or latest-series selection after ranking. Those preferences are now prompt criteria for the LLM reranker.

### Part 28 update - Short Token Matching Bug

We found why unrelated games like `Pinball FX Classic` and `Wanba Warriors` appeared for:

```text
a popular basketball game
```

The term:

```text
nba
```

was being matched as a raw substring.

That means:

```text
piNBA ll
WaNBA
```

were incorrectly treated as NBA/basketball-related.

We fixed this generally by changing short-term matching to token matching:

```text
nba must match a separate token
```

not any three letters inside another word.

After the fix:

```text
a popular basketball game
-> NBA 2K25
-> NBA 2K26
-> Freestyle 2: Street Basketball
-> World Basketball Tycoon
-> Pro Basketball Manager 2016
```

This is not a manual basketball filter. It is a general matching correction for short terms.

## Part 29 - Generic Popularity Guardrail

### Problem

The query:

```text
the most popular games
```

could still surface NBA/sports titles in quality mode.

This was not the old `nba` substring bug. The new cause was the LLM query planner:

```text
generic popularity request -> planner invents sports/basketball domains -> sports routes activate
```

So NBA appeared because the retrieval plan became too specific before ranking.

### Change

We added a generic-popularity guardrail.

If the user asks only for broad popularity, with no explicit genre, sport, franchise, person, object, mood, or theme, the system now keeps the plan broad:

```text
intent_type: popular_mainstream
implied_domains: []
candidate_families: []
suggested_title_terms: []
```

We also added a real `global_popularity` route. This route collects popular games across the whole database instead of borrowing a sport/category route.

### Ranking idea

For broad popularity queries, the final deterministic score now emphasizes:

```text
raw popularity + quality + small text relevance
```

This matters because otherwise a game with the word `game` or `life` in its metadata could beat a genuinely popular game just through BM25 text overlap.

### Extra validation

The LLM planner also once invented:

```text
excluded_title_terms: ["nba 2k"]
```

for:

```text
a popular basketball game
```

That was wrong because the user did not ask to exclude NBA 2K. We now only accept LLM exclusion terms when the excluded title/franchise is actually present in the user query or already detected by the deterministic fallback.

### Verification

With LLM query planning enabled and reranking disabled:

```text
the most popular games
routes: global_popularity 40, structured_intent 0, popularity_category 0
-> Team Fortress 2
-> Garry's Mod
-> Terraria
-> Black Myth: Wukong
-> ELDEN RING
```

For the specific sports query:

```text
a popular basketball game
routes: llm_title_suggestion 2, structured_intent 40, popularity_category 40, global_popularity 0
-> NBA 2K25
-> NBA 2K26
-> RoboDunk
-> VR SHOOT AROUND - Realistic basketball simulator -
-> Freestyle 2: Street Basketball
```

### Part 29 conclusion

NBA should appear for basketball intent, but not because a broad generic popularity query was accidentally interpreted as sports.

## Part 30 - Mixed Query Test After Popularity Guardrail

### Test setup

We tested the current recommender with:

```powershell
RAGLOOKER_ENABLE_LLM_QUERY_PLANNING=1
RAGLOOKER_ENABLE_REVIEW_RETRIEVAL=0
RAGLOOKER_ENABLE_REVIEW_STATS=0
RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL=0
```

We first tested deterministic ranking to inspect route behavior, then tested a smaller set with:

```powershell
RAGLOOKER_ENABLE_LLM_RERANK=1
RAGLOOKER_LLM_RERANK_CANDIDATE_COUNT=12
```

Answer generation was disabled during testing so the test focused on retrieval and ranking.

### Strong results

For:

```text
the most popular games
```

the planner stayed broad:

```text
implied_domains: []
suggested_title_terms: []
structured_intent: 0
popularity_category: 0
global_popularity: 40
```

With LLM reranking on, the top results were:

```text
Team Fortress 2
Terraria
Rust
Dota 2
Tom Clancy's Rainbow Six Siege
```

This confirms the NBA/sports leakage for generic popularity is fixed.

For:

```text
a popular basketball game
```

the system kept basketball-specific routes and returned:

```text
NBA 2K25
NBA 2K26
Draft Day Sports: Pro Basketball 2021
International Basketball Manager 23
International Basketball Manager 22
```

This confirms NBA still appears when the query actually implies basketball.

For:

```text
I want to use my batmobile
```

deterministic ranking returned:

```text
Batman: Arkham Knight
LEGO Batman 2
LEGO Batman: The Videogame
Batman: Arkham Asylum
Batman: Arkham City
```

The route evidence showed title-suggestion matches, which is the intended behavior for latent reference queries.

For:

```text
movie related games
```

the system returned:

```text
Late Shift
LEGO Jurassic World
LEGO Star Wars: The Force Awakens
She Sees Red - Interactive Movie
Death Come True
```

This is a good result for movie/cinematic intent.

### Mixed results

For:

```text
popular football game
```

deterministic ranking treated football as soccer/global football and returned:

```text
FIFA 22
EA SPORTS FC 25
EA SPORTS FC 26
eFootball
Ball 2D: Soccer Online
```

With LLM reranking on, the planner drifted toward American football and returned:

```text
Madden NFL 25
Madden NFL 26
EA SPORTS FC 25
Football Coach: College Dynasty
NFL Pro Era II
```

This shows that the deterministic fallback understands our football/soccer rule better than the LLM planner sometimes does.

For:

```text
what is the best sports game
```

the system returned strong sports franchises:

```text
Madden NFL 25
NBA 2K25
Madden NFL 26
NBA 2K26
FIFA 22
```

The relevance is good, but it repeats yearly franchises. Since we removed deterministic diversity, this is now a reranker-prompt issue rather than a hard filter issue.

### Weak results

For:

```text
relaxing game after work
```

LLM reranking improved the top three:

```text
Stardew Valley
Dorfromantik
Unpacking
```

but weak text-only candidates still appeared after them:

```text
Station to Station
Hentai Milf
```

This suggests we need stronger final-candidate discipline for weak filler candidates.

For:

```text
I want something like John Wick
```

the results included:

```text
Max Payne 2
Battlefield 2042
Second Sight
Suit for Hire
Atomic 79
```

The first result is good, but the rest are mixed. The planner sometimes loses the useful `Max Payne` / `SUPERHOT` title suggestions, so this is a query-planning stability issue.

### Timing

With LLM query planning and LLM reranking on, total search time was usually:

```text
9 to 15 seconds per query
```

Most of the time came from:

```text
LLM query planning: about 5-6 seconds
LLM reranking: about 4-5 seconds
```

### Part 30 conclusion

The broad popularity fix works. The next quality target is not generic popularity anymore; it is final candidate discipline:

```text
keep strong top matches,
avoid weak filler,
make LLM planning more stable for ambiguous sports and latent-reference queries.
```

## Part 31 - Planner Stability And Weak Filler Penalties

### Motivation

The mixed query tests showed that the main problem had moved from retrieval to final candidate discipline.

The system could find good candidates, but the final list could still include:

- unstable football interpretation
- weak text-only filler candidates
- adult/sexual games in non-adult mood queries
- missing deterministic latent-reference hints when the LLM planner forgot them

### Changes

We added planner validation and merging rules.

1. Preserve deterministic football interpretation:

```text
football -> soccer/global football
```

unless the query explicitly says:

```text
NFL
Madden
American football
```

This prevents the LLM planner from turning `popular football game` into Madden/NFL.

2. Merge deterministic title suggestions into LLM title suggestions.

This means known useful hints are not lost when the LLM returns an incomplete plan.

Example:

```text
John Wick -> Max Payne, SUPERHOT, Midnight Fight Express
```

3. Merge deterministic latent-reference context when a known reference is detected.

For example, `John Wick` now keeps:

```text
referenced_entities: john wick
implied_domains: stylish gun action, third person shooter, cinematic action
candidate_families: stylish gun action games, cinematic shooter games
```

even if the LLM planner adds weaker or noisier domains.

4. Add a weak-filler penalty.

If a query has a clear structured intent and a candidate only came from plain text retrieval with weak metadata overlap, its score is reduced.

This is not a hard manual filter. The candidate can still win if it has other strong evidence, but weak text-only matches are less likely to occupy the final slots.

5. Add an adult-content mismatch penalty.

Adult/sexual/fetish candidates are penalized unless the user explicitly asks for that kind of content.

### Reranker prompt update

The LLM reranker prompt now says more directly:

```text
If multiple candidates are from the same yearly franchise family, include only the latest release_year from that family unless the user explicitly asks to compare versions.
```

It also explicitly says:

```text
Avoid adult, sexual, or fetish games unless the user clearly asks for that content.
```

### Verification

With LLM query planning on and deterministic ranking:

```text
popular football game
-> FIFA 22
-> EA SPORTS FC 25
-> eFootball
-> EA SPORTS FC 26
-> Head Goal: Soccer Online
```

The plan stayed with soccer/global football suggestions:

```text
fifa, ea sports fc, efootball
```

For:

```text
relaxing game after work
```

the previous weak/adult filler disappeared. The top results became:

```text
PowerWash Simulator
Dorfromantik
Stardew Valley
Unpacking
PowerWash Simulator 2
```

With LLM reranking on:

```text
relaxing game after work
-> Dorfromantik
-> PowerWash Simulator
-> A Short Hike
-> Stardew Valley
-> Unpacking
```

For:

```text
I want something like John Wick
```

after merging deterministic latent-reference context, LLM reranking returned:

```text
Max Payne
Max Payne 3
SUPERHOT
Fracked
Insurgency: Sandstorm
```

This is better than before because the final list now includes both `Max Payne` and `SUPERHOT`.

### Remaining limitation

The LLM reranker still sometimes ignores the yearly-franchise prompt.

Example:

```text
a popular basketball game
-> NBA 2K25
-> NBA 2K26
...
```

This is now a reranker-following problem, not a retrieval problem. The retrieval routes correctly find NBA 2K candidates, but the LLM does not always choose only the latest representative when asked.

### Part 31 conclusion

The pipeline is now more stable:

```text
planner guardrails reduce intent drift
merged deterministic hints reduce forgotten latent references
weak-filler penalties reduce noisy final slots
```

The next remaining design decision is whether yearly-franchise latest selection should stay prompt-only or become a small deterministic post-processing rule.

## Part 32 - Embedding-First Hybrid Retrieval With FAISS

### Motivation

We wanted a more general improvement path than adding more LLM prompt rules.

The target was:

```text
better semantic retrieval
better generalization for vague prompts
better speed by reducing LLM planner dependency
```

The key idea:

```text
BM25 handles exact words and titles.
Embeddings handle meaning and vague intent.
FAISS makes embedding search fast.
```

### What changed

The recommender already had cached embedding support, but embeddings only affected the blended text score.

We added an explicit candidate route:

```text
embedding
```

This means embedding retrieval can introduce candidates into the candidate pool even when BM25 does not rank them highly enough.

Route evidence now shows:

```text
semantic embedding retrieval
```

We also added:

```text
RAGLOOKER_EMBEDDING_ROUTE_POOL_SIZE
```

Default:

```text
80
```

The hybrid launch script uses:

```text
120
```

### Build script

We added:

```text
build_game_embeddings.py
```

It builds or loads the cached embedding matrix and reports:

```text
embedding matrix shape
active backend
elapsed seconds
```

The full all-game cache was built with:

```powershell
$env:RAGLOOKER_MAX_GAMES="all"
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="1"
$env:RAGLOOKER_EMBEDDING_MODEL="nomic-embed-text"
$env:RAGLOOKER_EMBEDDING_BACKEND="faiss"
$env:RAGLOOKER_EMBEDDING_BUILD_PROGRESS="1"
uv run build_game_embeddings.py
```

Result:

```text
embedding matrix: 39175 x 768
backend: faiss
elapsed: about 232 seconds
```

This is a one-time cache build. Later runs load the cached matrix.

### Hybrid app script

We added:

```text
run_app_hybrid.ps1
```

It enables:

```text
embedding retrieval
FAISS
BM25 + embedding hybrid scoring
LLM reranking
LLM answer generation
LLM query planning disabled
```

The important speed choice is:

```text
RAGLOOKER_ENABLE_LLM_QUERY_PLANNING=0
```

This avoids the slow and sometimes unstable LLM planner while keeping the LLM reranker available.

### Important test lesson

The first 5,000-game embedding cache was not enough for final quality.

Many well-known difficult games are outside the first 5,000 database rows, so testing only that cache produced weak examples.

After building embeddings for all games, the results improved.

### Difficulty intent correction

The query:

```text
I want something quite hard to play for a casual gamer
```

has an ambiguity:

```text
casual gamer
```

does not mean:

```text
Casual genre
```

It means:

```text
hard for non-expert players
```

We added a general `difficult` category intent with terms such as:

```text
difficult
challenging
punishing
high skill ceiling
soulslike
roguelike
precision platformer
boss rush
bullet hell
metroidvania
```

When difficult context is present, the word `casual` no longer triggers the relaxing/casual-game route unless the query also explicitly says relaxing/cozy/chill.

### Fast hybrid verification

With full embeddings, FAISS, no LLM query planning, and no LLM reranking:

```text
I want something quite hard to play for a casual gamer
-> Dead Cells
-> Hollow Knight
-> ELDEN RING
-> Cuphead
-> Sekiro
```

Timing:

```text
about 4.9 seconds
```

For:

```text
I want a challenging but fair game with a high skill ceiling and rewarding mechanics
```

the results were:

```text
Dead Cells
Hollow Knight
ELDEN RING
Cuphead
ELDEN RING NIGHTREIGN
```

For:

```text
the most popular games
```

the result stayed strong and fast:

```text
Team Fortress 2
Garry's Mod
Terraria
Black Myth: Wukong
ELDEN RING
```

Timing:

```text
about 0.23 seconds
```

### Hybrid plus LLM reranking verification

With LLM reranking enabled but LLM query planning still disabled:

```text
I want something quite hard to play for a casual gamer
-> ELDEN RING
-> DARK SOULS: REMASTERED
-> DARK SOULS II
-> Hades
-> DARK SOULS III
```

Timing:

```text
about 13.7 seconds
```

For:

```text
I want a challenging but fair game with a high skill ceiling and rewarding mechanics
```

the result was:

```text
ELDEN RING
Dead Cells
Hollow Knight
DARK SOULS: REMASTERED
Hades
```

### Speed tradeoff

Without LLM reranking:

```text
roughly 0.2 to 5 seconds depending on query complexity
```

With LLM reranking:

```text
roughly 5 to 14 seconds
```

So the best current architecture is:

```text
fast mode:
BM25 + FAISS embeddings + deterministic expansion

quality mode:
BM25 + FAISS embeddings + deterministic expansion + LLM reranker
```

The LLM planner is no longer needed by default for these cases.

### Part 32 conclusion

Embedding-first hybrid retrieval is now active and usable. It improves general semantic retrieval while letting us reduce dependency on slow LLM query planning.

### Part 32 update - Full LLM Hybrid Launcher

We added:

```text
run_app_hybrid_full_llm.ps1
```

This script enables every major quality component:

```text
LLM query planning
BM25 retrieval
FAISS embedding retrieval
LLM reranking
LLM answer generation
```

It is useful for comparison against:

```text
run_app_hybrid.ps1
```

The difference is:

```text
run_app_hybrid.ps1          -> LLM query planning off
run_app_hybrid_full_llm.ps1 -> LLM query planning on
```

The full-LLM version may improve some latent-reference cases, but it can also reintroduce planner drift. So it should be treated as an experimental max-quality comparison mode, not necessarily the default.

## Part 33 - Pipeline Mode Comparison Report

### Goal

We compared the main pipeline configurations on the same prompt set and saved the prompt-by-prompt results to a text file.

### Script

We added:

```text
compare_pipeline_modes.py
```

The script runs these modes:

```text
fast_bm25
quality_llm_bm25
hybrid_embeddings
hybrid_full_llm
```

For this comparison, LLM answer generation is disabled so the report focuses on:

```text
retrieval
reranking
route evidence
latency
```

### Prompts tested

```text
I want something quite hard to play for a casual gamer
I want a challenging but fair game with a high skill ceiling and rewarding mechanics
the most popular games
a popular basketball game
a football game most people would know
a relaxing game I can play after work
a scary game that is actually famous
something like Call of Duty but not Call of Duty
I want to use my batmobile
I want a game like John Wick
```

### Output file

The report was saved at:

```text
.cache/pipeline_mode_comparison_20260508_132537.txt
```

### High-level observations

The hybrid modes generally gave strong results for difficult-game prompts.

Example:

```text
I want something quite hard to play for a casual gamer
```

`hybrid_embeddings` returned:

```text
ELDEN RING
Hollow Knight
Dead Cells
DARK SOULS: REMASTERED
Hades
```

The full LLM hybrid mode was slower and did not clearly beat the safer hybrid mode on every prompt.

Broad popularity stayed stable:

```text
the most popular games
```

returned globally popular games such as:

```text
Team Fortress 2
Garry's Mod
Terraria
Counter-Strike 2
Dota 2
```

Football/soccer stayed stable across modes:

```text
a football game most people would know
```

returned:

```text
FIFA 22
EA SPORTS FC 25
eFootball
EA SPORTS FC 26
```

Some LLM reranker calls returned invalid JSON and fell back to deterministic ranking. This happened in a few cases such as `John Wick` and `batmobile`, which means reranker output robustness is a useful future improvement.

### Part 33 conclusion

The comparison supports using:

```text
run_app_hybrid.ps1
```

as the practical default experiment mode because it gets most of the quality benefit from embeddings and LLM reranking while avoiding the extra instability and latency of LLM query planning.

## Part 34 - Unseen Prompt Generalization Check

### Principle

We decided not to keep adding improvements just to make one failing prompt look better.

From this point, a change should target a root cause, such as:

```text
missing general intent representation
weak candidate evidence
LLM reranker output robustness
poor metadata/profile representation
```

not a single example.

### Script

We added:

```text
evaluate_unseen_prompts.py
```

It tests unseen prompts that were not used as direct tuning targets.

The run used the practical hybrid setup:

```text
BM25
FAISS embeddings
deterministic planning
LLM reranking
LLM answer generation disabled
```

### Output file

The report was saved at:

```text
.cache/unseen_prompt_generalization_20260508_133919.txt
```

### Prompts tested

```text
I want a game where I will fail a lot but slowly get better
I want something mentally demanding, not based on fast reflexes
I want a game to zone out after a stressful day
I want a famous game about surviving with friends
I want a game where choices and story matter more than combat
I want a game that feels lonely and mysterious
I want a game I can play with friends that gets chaotic and funny
I want a game where I can build a base and defend it
I want a game that makes me feel like a detective
I want a game with deep systems that I can spend hundreds of hours learning
```

### What worked

Some prompts produced reasonable semantic matches through embeddings:

```text
choices and story matter more than combat
-> Repella Fella
-> Tyranny
-> VED
-> Dyscourse
```

```text
build a base and defend it
-> The Riftbreaker
-> Rogue Tower
-> WARSHIFT
```

```text
feel like a detective
-> Murders on the Yangtze River
-> Agatha Christie - The ABC Murders
-> Clue/Cluedo
```

### What failed or looked weak

Many prompts had:

```text
intent_type: general
implied_domains: []
candidate_families: []
suggested_title_terms: []
```

This means the system had no structured understanding for those intents and relied mostly on:

```text
text retrieval + semantic embedding retrieval
```

That produced drift for prompts such as:

```text
mentally demanding, not based on fast reflexes
famous game about surviving with friends
deep systems that I can spend hundreds of hours learning
```

The root cause is not one missing prompt rule. The root cause is that our general intent representation is too small.

### LLM reranker issue

Several cases used:

```text
deterministic-fallback: JSONDecodeError
```

This means the LLM reranker returned invalid JSON. The system still produced results, but the LLM did not contribute to ordering for those cases.

This is a root-cause issue in reranker robustness.

### Part 34 conclusion

The current hybrid pipeline generalizes somewhat, but the unseen test shows the next real improvement should not be more title-specific expansion.

Better root-cause directions are:

```text
1. build a broader reusable intent taxonomy
2. enrich game documents with offline profiles such as difficulty, social style, complexity, mood, and narrative focus
3. make LLM reranker JSON output more robust or add retry/repair logic
4. evaluate on unseen prompts after each change
```

## Part 35 - Guarded LLM Concept Expansion

### Motivation

The unseen-prompt test showed that deterministic planning often returned:

```text
intent_type: general
implied_domains: []
candidate_families: []
suggested_title_terms: []
```

For these cases, an LLM can help by translating vague user language into reusable retrieval concepts.

The key design constraint:

```text
The LLM should expand concepts, not inject game titles.
```

So instead of:

```text
mentally demanding -> Civilization, XCOM, Factorio
```

we want:

```text
mentally demanding -> strategic planning, problem solving, logical reasoning, critical thinking
```

### What changed

We added an optional mode:

```text
RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION=1
```

This mode is separate from:

```text
RAGLOOKER_ENABLE_LLM_QUERY_PLANNING
```

The concept expansion layer returns:

```text
expanded_concepts
avoid_concepts
intent_axes
```

It filters out direct title/franchise terms and stores axes as diagnostics instead of blindly adding them to the search query.

### Launcher

We added:

```text
run_app_hybrid_concept.ps1
```

Pipeline:

```text
deterministic planning
guarded LLM concept expansion when needed
BM25
FAISS embeddings
LLM reranking
LLM answer generation
```

### Important fixes during testing

The first concept prompt caused the model to copy enum text such as:

```text
slow|medium|fast|any
```

into the retrieval query.

That polluted retrieval and activated wrong routes.

We fixed this generally by:

```text
rejecting terms containing enum pipe characters
only accepting valid single axis values
keeping axes diagnostic-only instead of adding them to search_query
```

### Retrieval-focused unseen evaluation

We ran:

```text
evaluate_unseen_prompts.py
```

with:

```text
LLM concept expansion on
LLM reranking off
LLM answer generation off
```

Output:

```text
.cache/unseen_prompt_generalization_20260508_140535.txt
```

### Observed improvements

For:

```text
I want a game to zone out after a stressful day
```

the concept expansion produced:

```text
relaxing atmosphere
calming music
meditative gameplay
puzzle solving
crafting systems
```

Top results included:

```text
Dorfromantik
Unpacking
Zen Bound 2
Virtual Cottage
LOOP: A Tranquil Puzzle Game
```

For:

```text
I want a game where choices and story matter more than combat
```

the concept expansion produced:

```text
branching storylines
player choice impact
text based interactions
```

Top results included:

```text
Tyranny
Seers Isle
The Emperor's Own
```

For:

```text
I want a game where I can build a base and defend it
```

top results included:

```text
The Riftbreaker
Bunker Defense
MarZ: Tactical Base Defense
The Perfect Tower II
```

### Remaining weaknesses

Some prompts still produced weak or overly literal results:

```text
mentally demanding, not based on fast reflexes
```

returned small logic/word games instead of stronger strategy or management games.

This suggests that concept expansion alone is not enough. The game representation also needs richer offline profile fields such as:

```text
complexity
strategic depth
reflex demand
social mode
session style
narrative focus
```

### Part 35 conclusion

Guarded LLM concept expansion is a better root-cause direction than adding one-off title hints, but it is still experimental.

The next deeper improvement is likely:

```text
offline game profiles + embeddings over those profiles
```

rather than more query-side prompt tuning.

## Part 36 - Offline Game Profile Builder

### Motivation

Query-side expansion helps, but the unseen-prompt tests showed that the game-side documents are still too shallow.

The current embedding documents mostly contain:

```text
title
genres
tags
categories
short description
```

They often do not explicitly say:

```text
high strategic depth
low reflex demand
good for long learning curve
players liked the complex systems
players disliked repetition or bugs
```

So we started building offline game profiles.

### Script

We added:

```text
build_game_profiles.py
```

The script:

1. Selects games by popularity/recommendations.
2. Loads a small sample of English reviews for each game.
3. Sends metadata + review samples to the local Ollama model.
4. Saves one JSON object per game as JSONL.

### Profile fields

Each profile contains:

```text
core_experience
difficulty
reflex_demand
strategic_depth
complexity
narrative_focus
social_style
mood
session_style
good_for
not_good_for
what_players_liked
what_players_disliked
profile_text
```

The user specifically wanted likes and dislikes separated. These are stored as:

```json
"what_players_liked": [...],
"what_players_disliked": [...]
```

### Test run

We tested a small sample:

```powershell
$env:RAGLOOKER_GAME_PROFILE_MAX_GAMES="5"
$env:RAGLOOKER_GAME_PROFILE_REVIEWS_PER_GAME="6"
uv run build_game_profiles.py
```

Output:

```text
.cache/game_profiles_model-llama3.1_8b_games-5_reviews-6.jsonl
```

The five sampled games were:

```text
Counter-Strike 2
PUBG: BATTLEGROUNDS
Tom Clancy's Rainbow Six Siege
Terraria
Rust
```

Example profile signals:

```text
Counter-Strike 2
difficulty: high
reflex_demand: high
strategic_depth: medium
players liked: fast-paced gameplay, competition, active community
players disliked: steep learning curve, anti-cheat issues, overwhelming for new players
```

```text
Rust
difficulty: high
complexity: high
social_style: multiplayer, cooperative
players liked: immersive gameplay, challenging environment, social interaction
players disliked: competition from other players, lag/server issues, emotional distress from PvP
```

### Performance

The test took around:

```text
7-9 seconds per game
```

with:

```text
llama3.1:8b
6 reviews per game
```

This means full-database profiling would be expensive. The practical next step is to profile the most recommendable games first, such as:

```text
top 1000
top 5000
```

by recommendations/review count.

### Part 36 conclusion

We now have the offline profile generation step. The next integration step is to load these profiles into the recommender and include `profile_text`, `what_players_liked`, and `what_players_disliked` in retrieval evidence and final JSON results.

## Part 37 - Profile Integration Test

### Current profile file

After running the profiler longer, the current profile file is:

```text
.cache/game_profiles_model-llama3.1_8b_games-5000_reviews-8.jsonl
```

It currently contains:

```text
1904 game profiles
```

### Integration

We added profile loading to the recommender behind:

```text
RAGLOOKER_ENABLE_GAME_PROFILES=1
```

The recommender now:

1. Loads the JSONL profile file.
2. Attaches a profile to matching `GameRecord` objects.
3. Adds `profile_text` into BM25 searchable text.
4. Returns profile fields in the JSON result under:

```json
"game_profile": {
  "core_experience": "...",
  "difficulty": "...",
  "reflex_demand": "...",
  "strategic_depth": "...",
  "complexity": "...",
  "narrative_focus": "...",
  "mood": [...],
  "social_style": [...],
  "what_players_liked": [...],
  "what_players_disliked": [...]
}
```

This directly satisfies the requirement to return what players liked and disliked as separate fields.

### Launcher

We added:

```text
run_app_profiles.ps1
```

This mode uses:

```text
game profiles on
BM25 over metadata + profile_text
LLM concept expansion on
LLM reranking on
LLM answer generation on
embeddings off
```

Embeddings are off in this launcher because the current embedding cache was built before profile text was integrated. We should rebuild a profile-aware embedding cache later if we want FAISS to search over `profile_text`.

### Test observations

For:

```text
I want something quite hard to play for a casual gamer
```

the profile-enabled system returned:

```text
Dead Cells
Hollow Knight
ELDEN RING
Cuphead
Nioh: Complete Edition
```

The returned JSON now includes profile evidence. Example:

```text
Dead Cells
core_experience: roguelite/metroidvania action-platformer
difficulty: high
reflex_demand: medium
players liked: smooth gameplay, varied playstyle options
players disliked: difficulty spikes, repetitive gameplay
```

For:

```text
I want a game with deep systems that I can spend hundreds of hours learning
```

with concept expansion + profiles, strong profile-backed results appeared:

```text
Victoria II
Oxygen Not Included
Captain of Industry
```

Example profile evidence:

```text
Victoria II
complexity: high
strategic_depth: high
reflex_demand: low
players liked: depth and complexity
players disliked: steep learning curve
```

For:

```text
I want a game where choices and story matter more than combat
```

profile-backed results included:

```text
Detroit: Become Human
Slay the Princess
Breakout 13
```

Example:

```text
Detroit: Become Human
core_experience: narrative-driven adventure with player choice and consequence
reflex_demand: low
players liked: emotional storytelling, choice and consequence
players disliked: crashes/technical issues, length/repetition
```

### Remaining weaknesses

The profile integration does not solve every query yet.

For:

```text
mentally demanding, not based on fast reflexes
```

results were still too literal and small-scale:

```text
Take Notes
Fallacy Quiz
Wordle
```

This suggests we need either:

```text
more profiles for strategy/management games
better profile-aware embeddings
or a broader structured intent taxonomy for mental/strategic difficulty
```

### Part 37 conclusion

The profile integration is working. The recommender can now use and return player-like/player-dislike evidence. The next technical step is to rebuild embeddings over profile-enriched documents so semantic retrieval can benefit from profile fields, not only BM25.

## Part 38 - Profile-Aware Embeddings

### Motivation

After integrating profiles into BM25, the old FAISS embedding cache was stale because it was built before `profile_text` existed in the embedding document.

If we reused that cache, FAISS would still search only:

```text
title
genres
tags
categories
short description
```

not:

```text
difficulty
reflex demand
strategic depth
players liked
players disliked
```

### Cache fix

We changed the embedding cache filename to include a profile-aware label.

Now profile-aware embeddings and metadata-only embeddings use different cache files:

```text
profiles-off
profiles-<profile-file-stem>-size-<profile-file-size>
```

This prevents stale embedding reuse.

### Build

We rebuilt embeddings with:

```powershell
$env:RAGLOOKER_ENABLE_GAME_PROFILES="1"
$env:RAGLOOKER_GAME_PROFILE_PATH=".cache\game_profiles_model-llama3.1_8b_games-5000_reviews-8.jsonl"
$env:RAGLOOKER_ENABLE_EMBEDDING_RETRIEVAL="1"
uv run build_game_embeddings.py
```

Result:

```text
embedding matrix: 39175 x 768
backend: faiss
elapsed: about 523 seconds
profiles loaded: 1904
```

Only the currently profiled games include profile text. The remaining games still use metadata-only embedding documents.

### Launcher update

We updated:

```text
run_app_profiles.ps1
```

It now enables:

```text
game profiles
profile-aware FAISS embeddings
concept expansion
LLM reranking
LLM answer generation
```

### Test results

For:

```text
I want something mentally demanding, not based on fast reflexes
```

the profile-aware embedding run improved the top results:

```text
Into the Breach
Gloomhaven
Neuroshima Hex
```

Profile evidence:

```text
Into the Breach
turn-based strategy
reflex_demand: low
players liked: challenging and rewarding gameplay, replayability
players disliked: difficulty/frustration, limited narrative focus
```

For:

```text
I want a game with deep systems that I can spend hundreds of hours learning
```

results included:

```text
Pillars of Eternity
Oxygen Not Included
Dragon Cliff
From the Depths
WARNO
```

Profile evidence included:

```text
Oxygen Not Included
strategic_depth: high
reflex_demand: low
players liked: depth and complexity, resource/duplicant management
players disliked: steep learning curve, frustration from mistakes
```

For:

```text
I want a game where choices and story matter more than combat
```

results became much stronger:

```text
Detroit: Become Human
Undertale
Tyranny
The Life and Suffering of Sir Brante
The Walking Dead: A New Frontier
```

These results were backed by profile evidence such as:

```text
narrative-driven
player choice and consequence
reflex_demand: low
players liked: emotional storytelling, meaningful choices
```

For:

```text
I want something quite hard to play for a casual gamer
```

results remained strong:

```text
Dead Cells
Hollow Knight
ELDEN RING
Cuphead
Nioh: Complete Edition
```

with likes/dislikes included in JSON.

### Remaining limitation

The query:

```text
I want a famous game about surviving with friends
```

still drifted toward party/friend games instead of famous co-op survival games.

This is likely because the concept-expansion trigger skipped this query due to `popular_mainstream`, and because survival/co-op needs a broader structured taxonomy or profile coverage.

### Part 38 conclusion

Profile-aware embeddings are now active and materially improve semantic retrieval for profile-covered games. This is a stronger root-cause improvement than adding more one-off query fixes.

## Part 39 - Returning to the Cleaner Quality Baseline

### What we tested

We tested the earlier quality-style pipeline again, with:

```text
all games enabled
review retrieval disabled
review stats disabled
embedding retrieval disabled
game profiles disabled
LLM concept expansion disabled
LLM query planning enabled
LLM reranking enabled
LLM answer generation disabled for the diagnostic run
model: llama3.1:8b
temperature: 0.2
rerank candidates: 12
```

### Results

This version performed better on several broad, human-style prompts:

```text
the most popular games
-> Team Fortress 2
-> Garry's Mod
-> Terraria
-> Counter-Strike 2
-> Dota 2
```

```text
a popular basketball game
-> NBA 2K25
-> NBA 2K26
-> Hoops VR
-> International Basketball Manager 23
-> World Basketball Tycoon
```

```text
a football game most people would know
-> FIFA 22
-> EA SPORTS FC 25
-> EA SPORTS FC 26
-> Pro Soccer Online
-> WE ARE FOOTBALL 2024
```

```text
I want to use my batmobile
-> Batman: Arkham Knight
-> Batman: Arkham City
-> Batman: Arkham Asylum
-> LEGO Batman: The Videogame
-> Batman: The Telltale Series
```

### Idea

This version works well because the LLM query planner can use general world knowledge to produce useful title and franchise hints, then the deterministic search engine finds matching database candidates, and finally the LLM reranker chooses from those candidates.

The profile-aware embedding version is more semantically rich, but it is slower and depends on how many games already have profiles. At the moment, the simpler quality path is a better default for broad popularity, franchise, sport, and famous-title queries.

### Script update

We updated `run_app_quality.ps1` so it explicitly disables:

```text
RAGLOOKER_ENABLE_GAME_PROFILES
RAGLOOKER_GAME_PROFILE_PATH
RAGLOOKER_ENABLE_LLM_CONCEPT_EXPANSION
```

This prevents old environment variables from a previous profile or hybrid run from leaking into the quality baseline.

## Part 40 - Baseline Plus Experiment

### Goal

We wanted to add some of the newer evidence sources to the cleaner quality baseline without losing the behavior that felt better.

The baseline we wanted to preserve was:

```text
all games
LLM query planning on
LLM reranking on
LLM answer generation on
review retrieval off
game profiles off
LLM concept expansion off
```

### What we added

We created:

```text
run_app_quality_plus.ps1
```

This script keeps the baseline structure but adds:

```text
review stats on
FAISS embedding retrieval on
embedding model: nomic-embed-text
embedding weight: 0.25
embedding route pool size: 80
```

### Why these additions are safer

Review stats are relatively safe because they add popularity/reception evidence without reading individual comments.

Embeddings are also useful because they can catch meaning-based similarity that BM25 misses.

We kept these off in this version:

```text
game profiles
LLM concept expansion
review retrieval
```

because those can change the candidate pool more strongly and made some earlier runs feel less stable.

### Diagnostic test

We tested the plus setup with LLM answer generation disabled, so the test focused on retrieval and reranking.

For:

```text
a popular basketball game
```

results were:

```text
NBA 2K25
NBA 2K26
Basketball Pro Management 2015
Hoops VR
Blacktop Hoops
```

For:

```text
I want to use my batmobile
```

results were:

```text
Batman: Arkham Knight
Batman: Arkham Origins
Batman: Arkham City - Game of the Year Edition
Batman: Arkham Asylum Game of the Year Edition
LEGO Batman 3: Beyond Gotham
```

For:

```text
I want something mentally demanding, not based on fast reflexes
```

results were weak:

```text
Euclidean Skies
Wilderplace
Merri Puzzle
Power of Love
AMaze DOS
```

### Interpretation

The plus version is useful, but it is not automatically better than the clean baseline.

It improves or preserves some title/franchise/sport prompts, but the harder abstract-intent prompt still needs richer game understanding. That likely requires profiles, a better intent taxonomy, or profile-aware embeddings rather than only metadata embeddings.

### Current recommendation

Keep both scripts:

```text
run_app_quality.ps1
```

as the clean baseline, and:

```text
run_app_quality_plus.ps1
```

as the baseline-plus experiment.

This gives us a fair comparison point instead of replacing the version that felt better.

## Part 41 - Final Planner Improvement for Hybrid Concept Phrases

### Prompt that exposed the issue

The user asked what we should expect for:

```text
car football
```

Human expectation:

```text
Rocket League
```

or, if Rocket League is not in the database:

```text
closest available vehicle soccer / arcade car sports alternatives
```

### What was wrong

The baseline treated `car football` as normal global football/soccer.

Before the fix, the deterministic fallback expanded the query toward:

```text
FIFA
EA SPORTS FC
eFootball
soccer simulation
licensed league
```

This is understandable from a word-matching point of view, but wrong from a user-intent point of view. The word `car` changes the meaning of the whole phrase.

### Root-cause idea

Some short queries are hybrid concepts:

```text
vehicle + football/soccer
```

The planner should treat the combination as a new concept:

```text
vehicle soccer / arcade car football
```

not as ordinary football.

### What we changed

We added detection for queries that contain both:

```text
car / cars / vehicle / vehicles / driving / drive
```

and:

```text
football / soccer
```

When this pattern is detected, the fallback planner now adds:

```text
vehicle soccer
car soccer
car football
rocket league style
arcade driving sports
cars ball goal arena multiplayer pvp
score goals with cars
drive cars into a ball
```

It also avoids treating the query as ordinary FIFA/EA SPORTS FC football.

We updated the LLM query-planning prompt with the same instruction:

```text
If the request combines vehicles/cars with football or soccer, treat it as vehicle soccer or arcade car football, not as regular FIFA/EA SPORTS FC football.
```

### Dataset limitation

We checked the SQLite database and found:

```text
NO_ROCKET_LEAGUE_TITLE_FOUND
```

So the system cannot return Rocket League from the local database. This is an important report point: a grounded recommender can only recommend items that exist in its corpus.

### Test after the fix

With the clean quality baseline and LLM answer disabled for diagnostics:

```text
car football
-> Ball 2D: Soccer Online
-> Soccer Online: Ball 3D
-> Turbo Sliders Unlimited
-> Head Goal: Soccer Online
-> Hot Lap League: Deluxe Edition
```

```text
car soccer
-> Soccer Online: Ball 3D
-> Ball 2D: Soccer Online
-> Turbo Sliders Unlimited
-> Head Goal: Soccer Online
-> Hot Lap League: Deluxe Edition
```

Regression checks still worked:

```text
a popular basketball game
-> NBA 2K25
-> NBA 2K26
-> Freestyle 2: Street Basketball
```

```text
a football game most people would know
-> FIFA 22
-> EA SPORTS FC 25
-> eFootball
```

### Part 41 conclusion

This was a useful final improvement because it fixes a general class of short compositional queries rather than only memorizing one prompt. It also gives a strong report example of a RAG limitation: the intended answer may be obvious from world knowledge, but the final recommendation must still be grounded in the available database.

## Part 42 - Final Prompt Sweep and Reusable Planner Fixes

### Goal

Before stopping development and moving to the report, we ran one more prompt sweep with:

```text
prompts we had already tried
new unseen prompts
clean quality baseline
LLM answer disabled for diagnostics
```

During this run, Ollama was unavailable:

```text
planning: fallback: ConnectionError
ranking: deterministic-fallback: ConnectionError
```

This means the test measured the deterministic fallback behavior, not the full LLM-assisted behavior.

### Reports saved

The diagnostic outputs were saved to:

```text
.cache/final_prompt_check_quality.txt
.cache/final_prompt_check_quality_plus.txt
.cache/final_prompt_check_after_planner_fixes.txt
```

### Initial findings

Some tried prompts still worked well:

```text
a popular basketball game
-> NBA 2K25
-> NBA 2K26
-> Freestyle 2: Street Basketball
```

```text
a football game most people would know
-> FIFA 22
-> EA SPORTS FC 25
-> eFootball
```

```text
I want to use my batmobile
-> Batman: Arkham Knight
-> LEGO Batman 2
-> LEGO Batman 3
```

But the sweep exposed reusable planner weaknesses:

```text
not too hard
```

was being treated as:

```text
hard / difficult
```

and:

```text
manage a football club instead of playing matches
```

was being treated like regular FIFA/EA SPORTS FC football.

### Fixes added

We added reusable deterministic planner support for:

```text
negated difficulty
football/soccer management instead of direct play
restaurant/business management
physics/machine-building sandbox
detective/mystery investigation
short emotional accessible games
mental strategy / low-reflex demanding games
```

These are category-level improvements, not only single prompt fixes.

### Results after fixes

For:

```text
I want something mentally demanding, not based on fast reflexes
```

results became:

```text
XCOM: Chimera Squad
Neuroshima Hex
XCOM: Enemy Unknown
XCOM 2
Sid Meier's Civilization V
```

For:

```text
a game where I manage a football club instead of playing matches
```

results became:

```text
WE ARE FOOTBALL
New Star Manager
WE ARE FOOTBALL 2024
Pro 11 - Football Manager Game
Football, Tactics & Glory
```

For:

```text
I want a game where I can run a restaurant and slowly expand it
```

results became:

```text
TasteMaker
Cafeteria Nipponica
PlateUp!
Restaurant Empire II
Gaming Cafe Simulator
```

For:

```text
I want a game about being a detective in a rainy city
```

results became:

```text
Sherlock Holmes: The Devil's Daughter
Sherlock Holmes Chapter One
Chicken Police - Paint it RED!
The Testament of Sherlock Holmes
Sherlock Holmes: Crimes and Punishments
```

For:

```text
a game where I can build weird machines and test them
```

results became:

```text
Scrap Mechanic
Gadgeteer
TerraTech
Trailmakers
Besiege
```

For:

```text
I want a short emotional game that is not too hard
```

results became:

```text
Before Your Eyes
Just a To the Moon Series Beach Episode
To the Moon
Florence
GRIS
```

### Interpretation

This was a good final improvement pass because it targeted root causes:

```text
compositional meanings
negation
role intent
abstract category language
```

rather than only optimizing for one known prompt.

### Remaining limitation

The current deterministic planner is still a handcrafted layer. The report should say this clearly:

```text
LLM query planning improves flexibility when Ollama is available.
The deterministic planner improves robustness when the LLM is unavailable.
Both are useful, but neither fully replaces a learned recommender model or complete semantic game profiles.
```

## Part 43 - Prompt Sweep With Ollama Available

### Setup

We reran a representative prompt sweep after confirming Ollama was reachable.

The run used:

```text
clean quality baseline
model: llama3.1:8b
LLM query planning on
LLM reranking on
LLM answer generation off for diagnostics
```

Full output:

```text
.cache/final_prompt_check_with_ollama_quality_representative.txt
```

### Prompts tried

```text
a popular basketball game
a football game most people would know
I want to use my batmobile
car football
I want something mentally demanding, not based on fast reflexes
I want a game where I can run a restaurant and slowly expand it
a game where I can build weird machines and test them
a game where I manage a football club instead of playing matches
```

### Key results

```text
a popular basketball game
-> NBA 2K25
-> NBA 2K26
-> First Person Hooper
-> Blacktop Hoops
-> Freestyle 2: Street Basketball
```

```text
a football game most people would know
-> FIFA 22
-> EA SPORTS FC 25
-> EA SPORTS FC 26
-> Pro Soccer Online
-> WE ARE FOOTBALL 2024
```

```text
I want to use my batmobile
-> Batman: Arkham Knight
-> Batman: Arkham Asylum
-> Batman: Arkham City
-> Batman: Arkham Origins Blackgate
-> Batman: Arkham Origins
```

```text
car football
-> Backyard Soccer '98
-> Pixel Cup Soccer
-> Golazo! Soccer League
-> Super Arcade Soccer
-> Turbo Sliders Unlimited
```

```text
I want something mentally demanding, not based on fast reflexes
-> XCOM: Chimera Squad
-> Sid Meier's Civilization VI
-> Neuroshima Hex
-> Into the Breach
-> Slay the Spire
```

```text
I want a game where I can run a restaurant and slowly expand it
-> TasteMaker
-> Cafeteria Nipponica
-> PlateUp!
-> Corner Kitchen Fast Food Simulator
-> Good Pizza, Great Pizza
```

```text
a game where I can build weird machines and test them
-> Scrap Mechanic
-> Gadgeteer
-> Besiege
-> Trailmakers
-> TerraTech
```

```text
a game where I manage a football club instead of playing matches
-> WE ARE FOOTBALL
-> Pro 11 - Football Manager Game
-> WE ARE FOOTBALL 2024
-> Football, Tactics & Glory
-> Football School
```

### Observations

With Ollama available, LLM planning and reranking worked for most prompts.

One rerank call still returned invalid JSON:

```text
a game where I can build weird machines and test them
ranking: deterministic-fallback: JSONDecodeError
```

The deterministic fallback still produced good results for that case, which shows why the fallback is important.

The weakest case remains:

```text
car football
```

because Rocket League is absent from the local database, and the LLM introduced some regular soccer alternatives even though the planner also included vehicle-soccer terms.

## Part 44 - Reliability Fixes and LLM Model Comparison

### Reliability fix 1: Flask startup

We changed the Flask app startup from:

```python
app.run(debug=True)
```

to:

```python
app.run(debug=False, use_reloader=False)
```

The reason is that Flask's debug reloader can start the app twice. Since the app builds the search engine at startup, double startup can make the first app opening slower and more fragile.

### Reliability fix 2: LLM reranker JSON repair

The LLM reranker sometimes returned invalid JSON.

Before this fix:

```text
invalid reranker JSON -> deterministic fallback immediately
```

Now the system tries:

```text
invalid reranker JSON
-> ask the same local model once to repair the JSON
-> parse repaired ranked_app_ids
-> if repair also fails, use deterministic fallback
```

If repair succeeds, the ranking mode is marked as:

```text
llm:<model>+json-repair
```

The deterministic fallback is still necessary because some invalid model outputs cannot be repaired reliably.

### Model comparison setup

We ran a longer comparison with:

```text
clean quality baseline
all games
review retrieval off
review stats off
embeddings off
profiles off
concept expansion off
temperature 0.2
rerank candidates 12
```

Report saved to:

```text
.cache/llm_model_combination_report.txt
```

Prompts:

```text
a popular basketball game
I want to use my batmobile
car football
I want something mentally demanding, not based on fast reflexes
I want a game where I can run a restaurant and slowly expand it
a game where I can build weird machines and test them
a game where I manage a football club instead of playing matches
```

Configurations:

```text
deterministic_no_llm
llama3.1:8b full LLM
qwen3:14b full LLM
gemma4:e4b full LLM
```

Full LLM means:

```text
LLM query planning on
LLM reranking on
LLM answer generation on
```

### Timing summary

For seven prompts:

```text
deterministic_no_llm: about 27.5 seconds
llama3.1:8b full LLM: about 162.6 seconds
qwen3:14b full LLM: about 169.6 seconds
gemma4:e4b full LLM: about 137.0 seconds
```

The deterministic version is much faster. Full LLM usage is slower but gives better natural-language answers and sometimes better reranking.

### Quality observations

`llama3.1:8b` was generally solid and balanced.

Strong examples:

```text
mentally demanding, not fast reflexes
-> XCOM: Chimera Squad
-> Civilization VI
-> Neuroshima Hex
-> Into the Breach
-> Slay the Spire
```

```text
restaurant expansion
-> TasteMaker
-> PlateUp!
-> Cafeteria Nipponica
-> Corner Kitchen Fast Food Simulator
-> Chef: A Restaurant Tycoon Game
```

`qwen3:14b` gave strong structured results, especially for reasoning-heavy prompts:

```text
machine building
-> Besiege
-> Gadgeteer
-> Scrap Mechanic
-> TerraTech
-> Kerbal Space Program
```

It also handled mental strategy well:

```text
XCOM: Chimera Squad
XCOM: Enemy Unknown
Civilization: Beyond Earth
Civilization VI
Civilization VII
```

`gemma4:e4b` was the fastest full-LLM run and often produced good answers:

```text
machine building
-> Scrap Mechanic
-> Besiege
-> Gadgeteer
-> Trailmakers
-> Space Engineers
```

For the restaurant prompt, it gave:

```text
TasteMaker
Restaurant Empire II
Cafeteria Nipponica
PlateUp!
Chef Life: A Restaurant Simulator
```

### Weaknesses observed

The `car football` prompt remained weak across LLMs because Rocket League is missing from the local database.

Some models drifted back toward regular soccer:

```text
llama3.1:8b
-> FIFA 22
-> EA SPORTS FC 25
```

Other models stayed closer to arcade soccer, but still not vehicle soccer:

```text
qwen3:14b
-> Golazo! Soccer League
-> Super Arcade Soccer
-> Super Soccer Blast
```

`gemma4:e4b` had some reranker JSON failures:

```text
car football -> deterministic-fallback: JSONDecodeError
football management -> deterministic-fallback: JSONDecodeError
```

The deterministic fallback still produced usable results in those cases.

### Current recommendation

For a final demo:

```text
Use run_app_quality.ps1 with llama3.1:8b.
```

It is the most balanced option.

For the report:

```text
deterministic mode is fastest and robust
llama3.1:8b is the best default full-LLM mode
qwen3:14b can improve reasoning-heavy prompts but is heavier
gemma4:e4b is fast but had more JSON-format instability in this test
```

## Part 45 - Offline Profile Explanation Comparison

### Motivation

We wanted to test whether the extended offline game profiles help on fresh prompts.

Before testing, we noticed that profiles were used in retrieval and JSON output, but not explicitly included in the final LLM answer prompt.

We updated the answer prompt to include compact offline profile evidence when available:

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

### Setup

Model:

```text
llama3.1:8b
```

Profile file:

```text
.cache/game_profiles_model-llama3.1_8b_games-5000_reviews-8.jsonl
```

Profiles loaded:

```text
1904
```

Report saved to:

```text
.cache/offline_profiles_comparison_report.txt
```

Prompts:

```text
I want a game that feels like being lost in an alien ocean.
Give me a game where I can solve murders without much combat.
I want a game where I can build a spaceship from parts and test if it works.
I want a relaxing game about fishing with progression.
Give me a game where I can command a squad of soldiers turn by turn.
I want a game where I can survive in winter and manage scarce resources.
```

Configurations:

```text
quality_baseline_no_profiles
quality_with_offline_profiles_bm25
profiles_plus_profile_aware_embeddings
```

### Timing

For six prompts with full LLM answer generation:

```text
quality_baseline_no_profiles: about 141.9 seconds total
quality_with_offline_profiles_bm25: about 141.1 seconds total
profiles_plus_profile_aware_embeddings: about 144.9 seconds total
```

The profile runs were not meaningfully slower in this test. Most time was spent in LLM planning, reranking, and answer generation.

### Where profiles helped

For:

```text
I want a game that feels like being lost in an alien ocean.
```

baseline:

```text
Aquamarine
Loddlenaut
Deepest Trench
Subnautica
Subnautica: Below Zero
```

profile BM25:

```text
Subnautica
ABZU
Subnautica: Below Zero
Aquamarine
Loddlenaut
```

profile + embeddings:

```text
Subnautica
Biolum
Subnautica: Below Zero
ABZU
In Other Waters
```

The profile evidence for Subnautica included:

```text
core: Explore an alien underwater world filled with wonder and peril
reflex demand: low
strategic depth: high
players liked: immersive underwater world, atmospheric tension
```

For:

```text
Give me a game where I can command a squad of soldiers turn by turn.
```

baseline included some non-turn-based shooter drift:

```text
XCOM: Chimera Squad
Squad
Arma 3
Squad 44
Insurgency
```

profile + embeddings improved this to:

```text
XCOM: Chimera Squad
XCOM: Enemy Unknown
XCOM 2
Gears Tactics
Into the Breach
```

This is a strong profile/semantic retrieval win.

For:

```text
I want a relaxing game about fishing with progression.
```

profile + embeddings improved from broader relaxing games to direct fishing/progression games:

```text
Cat Goes Fishing
Chillquarium
Clawfish
Fishing Game
Unpacking
```

Cat Goes Fishing had profile evidence:

```text
relaxing atmosphere
variety of fish
upgrade gear and boats
low reflex demand
```

For:

```text
I want a game where I can survive in winter and manage scarce resources.
```

profiles kept Frostpunk 2 first and improved the explanation:

```text
core: city-building survival game
difficulty: high
reflex demand: low
management decisions and consequences
atmosphere and immersion
```

### Mixed cases

For:

```text
I want a game where I can build a spaceship from parts and test if it works.
```

all versions found Kerbal Space Program first.

The profile version improved the explanation because it could say:

```text
designing and launching spacecraft
learning orbital mechanics
steep learning curve
low reflex demand
```

but profile-aware embeddings also introduced some broader space management games after the top result.

### Conclusion

Offline profiles are useful for:

```text
abstract semantic prompts
difficulty/reflex/complexity explanations
player-liked/player-disliked evidence
queries where metadata alone causes drift
```

They are less useful for:

```text
simple popular-title prompts
queries where the exact title is already obvious from metadata
games outside the currently profiled 1904-game subset
```

For the final report, profiles should be presented as an experimental extension that improves semantic retrieval and explanation quality, especially when combined with profile-aware embeddings.

## Part 46 - Direct `uv run app.py` Defaults

### Goal

We wanted a new person to be able to run:

```powershell
uv run app.py
```

without needing to know which PowerShell launcher to choose.

### Change

We changed the Python-side defaults in `recommender.py` so a direct app run now behaves like the quality-plus setup:

```text
all games
review retrieval off
review stats on
FAISS embedding retrieval on
embedding model: nomic-embed-text
embedding weight: 0.25
embedding route pool size: 80
game profiles off
LLM concept expansion off
LLM query planning on
LLM reranking on
LLM answer generation on
model: llama3.1:8b
temperature: 0.2
timeout: 180 seconds
```

The explicit scripts still override these defaults when needed.

### Documentation

We updated:

```text
HANDOFF_GUIDE.md
README.md
```

to explain that:

```text
uv run app.py
```

is now the recommended direct run command, while:

```text
run_app_quality.ps1
```

remains the cleaner metadata-only baseline.

### Verification

With no custom `RAGLOOKER_*` environment variables set, the app reported:

```text
review_retrieval_enabled: False
review_stats_enabled: True
embedding_retrieval_enabled: True
embedding_retrieval_available: True
game_profiles_enabled: False
llm_query_planning_enabled: True
embedding_model: nomic-embed-text
embedding_backend: faiss
```

The test fell back from LLM calls because Ollama was not reachable in that shell, but the default configuration itself was correct.

## Part 47 - Strategy Router Comparison (Five Modes)

### Goal

We ran `compare_strategy_router.py` to test whether the strategy router and game profiles actually improve the final top-5, or mostly add latency, on top of the clean quality and quality-plus setups.

### Setup

The script runs the same 14 prompts through five staircase modes, each enabling one more layer than the previous one:

```text
quality_baseline      LLM planning + LLM rerank, no embeddings/profiles/router
quality_plus          + review stats + FAISS embeddings
router_deterministic  + deterministic strategy router + concept expansion
router_llm            + LLM strategy router for low-confidence cases
router_profiles       + game profiles available
```

LLM answer generation is disabled, so the comparison focuses on routing, retrieval, and reranking. All caches (embeddings, review stats) were warm.

### Output file

```text
.cache/strategy_router_comparison_20260530_164712.txt
```

### Latency

This run was slow end-to-end (about 2.4 hours of measured search time). Per-mode timing across the 14 prompts:

| Mode | Mean total_search | Max | Sum |
| --- | ---: | ---: | ---: |
| quality_baseline | 111.1s | 158.2s | 1555.4s |
| quality_plus | 113.0s | 156.0s | 1581.6s |
| router_deterministic | 117.7s | 145.8s | 1648.4s |
| router_llm | 140.8s | 214.9s | 1971.9s |
| router_profiles | 130.4s | 188.2s | 1825.5s |

Grand total measured search time across modes: about 8583s = 143 min.

Two clear cost facts:

- `router_llm` is the most expensive mode (mean 141s, max 215s) because it adds an extra LLM strategy-router call plus LLM concept expansion, and it triggered several `llm:llama3.1:8b+json-repair` retries.
- Even `quality_baseline` averaged ~111s per prompt here, far slower than earlier light-config runs. The latency is dominated by repeated `llama3.1:8b` CPU calls (planning + rerank, plus concept expansion in router modes), not by data loading, since caches were warm.

### Quality: does the router change the #1?

For 6 of 14 prompts every mode returned the same top-1:

```text
a popular basketball game            -> NBA 2K25
a football game most people would know -> FIFA 22
I want to use my batmobile           -> Batman: Arkham Knight
I want something mentally demanding   -> XCOM: Chimera Squad
command a squad of soldiers turn by turn -> XCOM: Chimera Squad
survive in winter and manage scarce resources -> Frostpunk 2
```

These are popular / franchise / named-reference prompts. The router and profiles add 10-40% latency with no top-1 benefit, confirming the earlier conclusion that the clean baseline or quality-plus is the right setup for this query family.

For the other 8 prompts the top-1 (or the surfaced set) differed by mode. The meaningful cases:

- `Give me a game where I can solve murders without much combat.` This is the clearest router win. `quality_baseline` returned mostly Sherlock Holmes adventure titles, while `router_deterministic` surfaced `Return of the Obra Dinn` and `The Case of the Golden Idol` at the top, and `router_llm` led with `The Case of the Golden Idol`. Pure-deduction, combat-free games match the "without much combat" constraint better. The router's `abstract_profile_semantic` strategy promoted exactly the games the baseline buried.

- `car football` Compositional query with the target game (Rocket League) absent from the DB. `quality_baseline` and `router_profiles` returned `FIFA 22` at #1 (ordinary soccer, wrong intent), while `quality_plus`, `router_deterministic`, and `router_llm` returned `Golazo! Soccer League` and avoided the plain FIFA/EA trap. The router's stated reason ("avoid ordinary FIFA/EA football routing") matched its behavior. Supports the earlier lesson that short compositional queries need planner/router guardrails.

- `build a spaceship from parts and test if it works` A router regression that the LLM router recovered. `quality_baseline`, `quality_plus`, `router_llm`, and `router_profiles` all kept `Kerbal Space Program` at #1 (the ideal answer), but `router_deterministic` demoted it and led with `Starship Corporation` (a management sim, weaker fit). The deterministic router's `quality_plus_default` route hurt here; the LLM router corrected it.

- `feels like being lost in an alien ocean` All modes agreed on Subnautica at the top (profiles swapped to `Subnautica: Below Zero`), but the concept-expansion modes (`router_llm`, `router_profiles`) additionally surfaced atmospheric semantic matches such as `In Other Waters`, `Beyond Blue`, and `Harold Halibut`, giving a more varied set for an abstract mood query.

- `build weird machines` (router_deterministic -> `Gadgeteer` vs baseline `Scrap Mechanic`) and `football club management` (sequel swap `WE ARE FOOTBALL 2024` vs `WE ARE FOOTBALL`) were cosmetic reorderings within an already-correct set.

### Reliability note

On `build weird machines`, `router_profiles` logged `planning=fallback-disabled, ranking=deterministic` (the LLM step was skipped and it fell back) yet still produced a strong result set in the fastest time of that prompt (41.8s). This is another data point for the deterministic-fallback robustness story.

### Part 47 conclusion

The strategy router earns its cost only on abstract constraint / mood prompts, where it can re-route to semantic/profile retrieval and surface games the keyword-led baseline misses (the murders/Obra Dinn case is the strongest example). On popular, franchise, and named-reference prompts it changes nothing except latency.

Between the router variants, `router_deterministic` is the cheapest router and captures most of the wins, but it can regress strong baseline answers (the Kerbal Space Program case). `router_llm` fixes those regressions at a real latency cost (mean 141s, plus json-repair retries). `router_profiles` did not show a unique win on this 14-prompt set and occasionally fell back toward baseline behaviour, consistent with the known limited profile coverage (~1904 games).

This matches and refines the existing project conclusion: no single setup wins everywhere. Use clean quality / quality-plus as the default; reserve the router (preferably the LLM router for stability) for abstract intent prompts where semantic re-routing pays off. The full latency cost makes the all-modes sweep an offline analysis tool, not an interactive path.

## Part 48 - Embedding-Based Routing: Query Embeddings vs. Fixed Anchor Words

### Motivation

The deterministic strategy router decides "is this an abstract / preference query?" by **exact keyword matching**. In `deterministic_strategy_plan` it intersects the query tokens with a hardcoded set:

```text
reflex, reflexes, demanding, mental, mentally, complex, complexity,
strategic, strategy, systems, choices, choice, story, narrative,
combat, progression, survive, survival, scarce, resources
```

If any of those words appears (and the query has >= 5 tokens), the query routes to `abstract_profile_semantic`, which turns on concept expansion, embedding retrieval, and profile preference.

The weakness is that this is **fixed-word matching**, not meaning. A query can be clearly abstract while using none of those exact words:

```text
"a game that feels like being lost in an alien ocean"
"a calm game to unwind with after a long day"
"a haunting atmosphere that sticks with you afterwards"
```

None of these contain a keyword from the set, so the keyword router lets them fall through to the generic plan. Earlier analysis (Part 47) showed only the expensive LLM strategy router rescued such queries, and even it did so inconsistently.

### Idea: compare the query embedding to fixed concept anchors

We already use embeddings for *retrieval* (matching a query vector against game vectors). The new idea is to use embeddings for *routing*: instead of asking "does the query contain word X", ask "does the query *mean* something abstract" by measuring its semantic similarity to a couple of fixed reference sentences.

We define two fixed **anchor sentences** (constants in `recommender.py`):

```text
ABSTRACT_ROUTER_ANCHOR =
  "a mentally demanding and complex experience that rewards strategic thinking,
   meaningful choices and narrative depth over fast reflexes; atmospheric mood,
   survival and scarce-resource pressure, slow progression, and an immersive
   sense of place or emotion"

CONCRETE_ROUTER_ANCHOR =
  "a specific well-known video game, sports title, or franchise identified by
   its name, genre, platform, or popularity"
```

These anchors are the embedding equivalent of the hardcoded keyword set: the abstract anchor is a prose description of everything the keyword list was trying to capture, and the concrete anchor describes the opposite kind of request (named games, sports, franchises, popularity).

### How the score works (contrastive margin)

`abstract_semantic_score(query)` embeds three texts with the same `nomic-embed-text` model used for retrieval — the query, the abstract anchor, the concrete anchor — L2-normalizes each (so a dot product equals cosine similarity), and returns:

```text
margin = cos(query, ABSTRACT_ROUTER_ANCHOR) - cos(query, CONCRETE_ROUTER_ANCHOR)
```

The **margin**, not the absolute similarity, is the key. We first tried a single anchor with an absolute cosine threshold, but it separated poorly: embeddings rate almost anything game-related as fairly similar to the abstract anchor, so a concrete query like "popular basketball game" still scored high in absolute terms. The *difference* between the two anchors separates cleanly:

- abstract queries lean toward the abstract anchor -> margin positive
- concrete queries lean toward the concrete anchor -> margin negative

Measured margins (nomic-embed-text):

```text
abstract prompts:  about +0.04 .. +0.16
concrete prompts:  about -0.04 .. -0.10
```

So a threshold of `0.0` sits cleanly between the two groups.

### How it plugs into the router

In `deterministic_strategy_plan`:

```text
keyword_profiles_signal   = query tokens intersect the hardcoded set   (old behavior)
abstract_score            = abstract_semantic_score(query)             (new, may be None)
embedding_profiles_signal = abstract_score is not None and abstract_score >= EMBEDDING_ROUTER_THRESHOLD
has_profiles_signal       = keyword_profiles_signal OR embedding_profiles_signal
```

So the embedding signal is an **OR** alongside the keyword signal: either the exact words OR a sufficiently abstract meaning routes the query to `abstract_profile_semantic`. An embedding hit also waives the >= 5-token guard (a semantic match already establishes abstractness). The router records which signal fired via `profiles_signal_source` (`keyword` / `embedding` / `none`) and the `abstract_score`, so the decision is visible in the output.

Crucially, this abstract branch sits **below** the franchise / sport / popularity branches (vehicle-football, football-management, generic-popularity, popular-sport, cultural-reference all return earlier). A concrete query matches one of those first and never reaches the embedding check — so the negative margin is a second safety net, not the only guard.

### Configuration (default off)

```text
RAGLOOKER_ENABLE_EMBEDDING_ROUTER      default 0   (feature flag; off keeps old keyword-only behavior)
RAGLOOKER_EMBEDDING_ROUTER_THRESHOLD   default 0.0 (margin threshold, on the contrastive scale above)
```

When the flag is off, `abstract_semantic_score` returns `None` immediately and the router behaves exactly as before. The two anchor vectors are embedded once and cached (`_router_embed_cache`), so the per-query cost is a single embedding call, not three — and no LLM generation call at all.

### Why this is better than fixed words

Fixed-word matching can only fire on the exact tokens someone thought to list; it is blind to paraphrase. Embedding the query and comparing it to a fixed *meaning* generalizes to phrasings the list never anticipated, while staying deterministic and cheap (one cached embed + two dot products) — unlike the LLM strategy router, which costs a full generation call and varies run to run.

### Verification (mechanism)

A direct check of `deterministic_strategy_plan` with the flag on (file-verified output) confirmed the routing decision:

```text
ABSTRACT (margin > 0 -> abstract_profile_semantic, signal=embedding):
  margin=0.071  "a game that feels like being lost in an alien ocean"
  margin=0.049  "a calm game to unwind with after a long day"
  margin=0.163  "a haunting atmosphere that sticks with you afterwards"
CONCRETE (not upgraded):
  "a popular basketball game"  -> popular_sport     (signal=none)
  "the most popular games"     -> global_popularity (signal=none)
```

So abstract paraphrases with no keyword overlap are caught by meaning, and concrete queries keep their existing routes.

### Status

An earlier comparison attempt was invalid (the test harness set the threshold to 0.55, which is impossible on the contrastive-margin scale, so the embedding arm upgraded 0/12); that bug is fixed (threshold 0.0).

### Comparison results

We ran `compare_router_abstract.py` over 12 deliberately abstract / figurative prompts that contain **none** of the hardcoded keywords, through three routers (`router_keyword`, `router_embedding`, `router_llm`), with LLM reranking disabled so the report isolates the routing decision and the retrieved candidates. Output (clean run, 0 errors):

```text
.cache/router_abstract_comparison_20260531_095717.txt
```

Abstract-route counts (how many of 12 prompts each router sent to `abstract_profile_semantic`) and mean latency:

| Router | routed abstract | mean latency |
| --- | ---: | ---: |
| router_keyword | 0 / 12 | 78.9s |
| router_embedding | 12 / 12 | 80.9s |
| router_llm | 8 / 12 | 96.3s |

- **router_keyword caught 0/12** — every prompt fell through to the generic `quality_plus_default` plan, confirming the keyword router's structural blind spot on paraphrased abstract queries.
- **router_embedding caught 12/12** (all via `signal=embedding`, margins +0.008..+0.163), upgrading the plan on every prompt where the keyword router did not.
- **router_llm caught 8/12**, missing four: *"I want to feel like a detective piecing together clues"*, *"a calm game to unwind with after a long day"*, *"I want to outwit my opponents with cleverness, not speed"*, and *"a haunting atmosphere that sticks with you afterwards"* (left on the generic plan). Same query family, inconsistent verdict — the non-determinism noted in Part 47.

So on this set the embedding router has the **highest recall (12/12 vs 8/12)** and is **faster than the LLM router (80.9s vs 96.3s)**, while being fully deterministic and using no LLM generation call. (Note: the embedding router's mean latency is slightly above the keyword router's 78.9s — the extra cached embedding call — but it routes abstract where the keyword router never does.)

### Result quality, not just labels

Routing to `abstract_profile_semantic` also changed the retrieved games. Example — *"a game about quiet grief and slowly letting go"*:

```text
router_keyword : Before Your Eyes, Forgotten Hope, Pine: A Story of Loss, Leila, Carry Onward
router_embedding: Before Your Eyes, Carry Onward, Leila, Reviver, Before I Forget
```

The embedding route dropped a weaker keyword hit (Forgotten Hope) and surfaced more on-theme memory/loss titles (Reviver, Before I Forget). Top-5 set overlaps (mean over 12 prompts): embedding-vs-keyword **2.58/5**, embedding-vs-LLM **1.50/5** — so the embedding router's results differ substantially from both; it is not merely relabeling the keyword set.

### Part 48 conclusion

Embedding-based routing closes the keyword router's blind spot on paraphrased abstract queries, and on this 12-prompt set it does so better than the LLM strategy router: higher recall (12/12 vs 8/12), lower latency (80.9s vs 96.3s), fully deterministic, and no LLM generation call. It reproduces the LLM router's Part 47 strength (re-routing abstract/mood queries to semantic retrieval) more cheaply and reliably. This refines Part 47's tentative "prefer the LLM router for stability": for *abstract-intent detection* the embedding router is the stronger and cheaper choice. It ships behind a default-off flag (`RAGLOOKER_ENABLE_EMBEDDING_ROUTER`), so existing behaviour is unchanged until enabled. Open follow-ups: a larger **concrete** control set to confirm precision (this run measured recall on abstract prompts; concrete queries were spot-checked separately and not wrongly upgraded), and possibly additional anchors (e.g. a dedicated mystery/deduction anchor) for finer routing.

**Anchor-bounded caveat (added after Part 49 follow-up).** The 12/12 recall above was measured on prompts that are all mood / atmosphere / emotion flavored — i.e. semantically *adjacent to the single abstract anchor*. A later off-anchor test (Part 49) shows recall drops to 5/8 on abstract preferences that are unlike the anchor (art style, humor, customization, procedural replayability). So this result should be read as **"12/12 on anchor-adjacent abstract prompts,"** not "12/12 on abstract prompts in general." The embedding router widens the keyword router's blind spot but does not remove it — it moves the boundary from "exact listed words" to "near this one anchor sentence."

## Part 49 - Routing Follow-ups: Off-Anchor Recall and LLM-Router Nondeterminism

### Motivation

Part 48 left two questions open: (1) the 12 test prompts, while sharing no literal words with the keyword set or anchor, were all in the anchor's mood/atmosphere theme — does the embedding router generalize to abstract queries *unlike* the anchor? (2) why did the LLM router miss 4/12 and run slowest? We ran a targeted diagnostic (`compare_router_abstract`-style, but isolating these two questions; results verified from file).

### B1 - Off-anchor abstract prompts

We tested 8 abstract / preference prompts deliberately far from the anchor's mood/survival/narrative theme (none share a keyword with the router). The embedding router caught **5/8**:

```text
margin=0.073  routed   a really satisfying economy loop
margin=None   MISSED   gorgeous hand-drawn art
margin=None   MISSED   a great sense of humor
margin=None   MISSED   deep character customization
margin=0.008  routed   the soundtrack carries the whole experience (barely)
margin=0.047  routed   extremely responsive tight controls
margin=0.078  routed   a huge open world to get lost in
margin=None   MISSED   very replayable procedural generation
```

Concrete controls (basketball, most-popular, football) all correctly stayed non-abstract.

The three misses are legitimate abstract preferences (aesthetics, humor, customization, procedural replayability) that are semantically distant from a mood/survival/narrative anchor, so their contrastive margin is <= 0 and they fall through to the generic plan. This confirms the design limit: **a single anchor only recognizes abstractness that resembles that anchor.** The embedding router inherits a wider version of the keyword router's blind spot, not a cure for it. The fix is multiple concept anchors (aesthetics, humor, mechanics-depth, replayability, ...) or a broader "abstract-preference vs. concrete-lookup" framing, with the route firing if the query clears any abstract anchor.

### B2 - Why the LLM router missed (3 repeats per prompt)

We re-ran the 4 prompts the LLM router missed in the Part 48 comparison through the router 3x each (llama3.1:8b, temp 0.2), capturing the raw JSON. There were no crashes or JSON failures — the misses are nondeterminism and shallow constrained-classification:

```text
detective piecing together clues : abstract, generic, abstract   -> 2/3 (flips run to run)
calm game to unwind              : abstract, abstract, abstract   -> 3/3 (the single-shot run rolled unlucky)
outwit opponents with cleverness : generic, generic, generic     -> 0/3 (reason text SAYS "abstract preference", label says generic)
haunting atmosphere              : profiles(!), generic, abstract -> 1/3 (one invalid label -> silent fallback)
```

Three distinct failure modes, all evidenced:

1. **Run-to-run nondeterminism even at temp 0.2** — the same prompt routes differently across identical calls (detective 2/3, haunting 1/3). A single-shot comparison therefore *undercounts* the LLM router; its 8/12 is partly luck. "calm game to unwind" actually routes abstract 3/3 here — it only missed in the comparison because that was one sample.
2. **Reason/label mismatch** — for "outwit opponents" the model's own `reason` field says the query is an abstract preference, then it emits `quality_plus_default` anyway (0/3). An 8B model reasons about abstractness but doesn't reliably map it to the constrained label.
3. **Invalid labels** — one "haunting atmosphere" run returned `strategy=profiles`, which is not in the allowed set, so the code silently falls back to the deterministic generic plan.

The embedding router has none of these: a cosine margin is identical every run, cannot emit an out-of-set label, and cannot contradict its own stated reason.

### Part 49 conclusion

Both routers are bounded, in different ways. The embedding router is **deterministic but anchor-bounded** — perfect recall near its anchor, misses abstractness unlike it (5/8 off-anchor); widen it with more anchors. The LLM router is **broad but unreliable** — it can in principle recognize any abstractness, but at temp 0.2 on llama3.1:8b it flips run to run, mismatches reason vs. label, and occasionally emits invalid labels, so its per-call recall is low and noisy. For a deterministic, cheap default the embedding router (with additional anchors) is the better foundation; the LLM router would need a larger model, majority-vote-over-N, or strict label validation with retry to become dependable, all of which cost more.
