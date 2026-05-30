[11:33, 13/5/2026] Alphan School Uzun: For running this in your computer first you will need to download ollama from the internet which helps you run the LLMs in your local computer.
Then you can write these commands in your terminal to get the system going

ollama serve
cd "PATH_TO_THIS_FOLDER\raglooker"
uv sync
ollama pull llama3.1:8b
ollama pull nomic-embed-text
ollama run llama3.1:8b "say ready"
uv run app.py
[11:34, 13/5/2026] Alphan School Uzun: ollama run llama3.1:8b "say ready"
uv run app.py

after the first time just using these two should be ok.
[11:34, 13/5/2026] Alphan School Uzun: I have used codex a lot so I suggest you to use another agent like this which makes the organization and general understanding quite easier.
I left you two .md files handoff guide and the report guide which could be useful. Also most of the things I tried is in the Implementation_Log if you need a more detailed look at the things I tried.
[11:35, 13/5/2026] Alphan School Uzun: Now the current pipeline has the following things happening

1- User query: User's request for the game.

2- LLM based planning: to turn vague queries into more searchable texts.

3- Intent and Word Matching: Taking the LLM planned query and trying to match the data by using BM25 (a word matching algorithm) and FAISS(a meaning matching method using word embeddings) gives candidate games.

4- LLM reranker: Candidate games go into an LLM reranker and it can possibly give a reranked version of the candidates.

5- LLM answer: Then another LLM prompt gives the suggestion text in the app.
[11:35, 13/5/2026] Alphan School Uzun: Here the more important thing in performance was improving the query or improving the database information about the game.
[11:35, 13/5/2026] Alphan School Uzun: LLM based planning (2-) made query performance significantly better.
[11:36, 13/5/2026] Alphan School Uzun: For improving the database information I tried adding features like core experience, difficulty, reflex demand, strategic depth, complexity, narrative focus, mood, social style, what players liked, and what players disliked by combining the review data with an LLM offline, but for one game this can take like 10-20 seconds by running the script build_game_profiles.py. I was only able to get close to 1900 games by running it for 2-3 hours so I stopped this idea, but you can use the current profile-aware embeddings with run_app_profiles.ps1.
[11:36, 13/5/2026] Alphan School Uzun: Also if you want to do more profiles you can do so by using these commands in the terminal
$env:RAGLOOKER_GAME_PROFILE_MAX_GAMES="5000"
$env:RAGLOOKER_GAME_PROFILE_REVIEWS_PER_GAME="8"
$env:RAGLOOKER_OLLAMA_MODEL="llama3.1:8b"
$env:RAGLOOKER_OLLAMA_TEMPERATURE="0.2"
$env:RAGLOOKER_OLLAMA_TIMEOUT_SECONDS="240"

uv run build_game_profiles.py
[11:36, 13/5/2026] Alphan School Uzun: Lastly, you are able to try different combinations of the pipeline by turning parts on or off using the .ps1 files. For example, run_app_fast.ps1 uses the fast deterministic version, run_app_quality.ps1 uses the cleaner LLM-based baseline, run_app_quality_plus.ps1 adds review stats and embeddings, and run_app_profiles.ps1 uses the offline profile extension.
[11:37, 13/5/2026] Alphan School Uzun: Now the game suggestions are quite satisfactory but it can take a while to get the suggestions. The increase in time mostly comes from the LLM parts in the pipeline.