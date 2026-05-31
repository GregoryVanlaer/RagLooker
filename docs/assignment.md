In this assignment, you will construct a recommender system for games on Steam using LLMs.

Data

The starter code and data set can be downloaded here. The zip file contains a README.MD file with more information. Extract the zip file to a folder of your choice.

Data about games on the Steam store was scraped up until the beginning of April 2026. Only games with more than 25 reviews were kept in the data set. For each game, only the most recent 500 English reviews where scraped.

The data was saved in a sqlite database (steam_games_reviews_25.sqlite) in these tables:

games: game data
reviews: user reviews
The starter code consists of a simple Flask web app (a single frontend page and some backend API endpoints) and a dummy implementation of a recommender system.

Objective

The file recommender.py contains a dummy scaffold implementation. Your task is to extend this scaffold and create an LLM-driven recommender engine.

You will most likely need an embedding model to embed the game information in vectors
You might want to store these in a vector database for faster lookup
Then craft a prompt to give to an LLM with the retrieved context
You can also incorporate the reviews table if you want recommendations grounded in player feedback instead of game data alone
You can add whatever Python package you want to this repo (uv add <packagename>)
You don't need to use a cloud LLM provider, you can call models running in a local Ollama installation, and small models such as Phi 3.5 or the recent Gemma 4 will probably work well enough for this task.

Open recommender.py, read the comments and replace:

retrieve_candidates()
rank_candidates()
generate_answer()
Keep the JSON shape returned by search() the same so the Flask API and frontend continue to work.

Feel free to make other modifications, but make sure the Flask app can be properly started. Both the web frontend and the API backend will be used to check your recommendations.

If your note very familiar with games and want to check if your recommendations make sense, you can check out the Steam Store, which lists some "similar games" for every game. At the very least you'd expect your LLM to be somewhat overlapping. Also interesting is to try to give your prompt to ChatGPT (the web version) and see if the suggestions given their match with your system. Are yours better, more niche?

Installation and Running

Make sure the package manager uv is installed on your system: see https://docs.astral.sh/uv/.

Then install the packages by running:

uv sync

Then run the Flask app using:

uv run flask --app app run --debug
Or:

uv run app.py
Then open http://127.0.0.1:5000 in your web browser.

Deliverables

Your report for this part should contain an overview of the technology stack you implemented, models you tried, etc. A short description suffices
For this assignment, make sure to hand in your full codebase, but YOU DO NOT NEED to include the .sqlite file (this avoids having to submit huge zip files)
You do not hand in each assignment separately, but hand in your completed lab report containing all four assignments on Sunday May 31st. For an overview of the groups, see Toledo. Note for externals (i.e. anyone who will NOT partake in the exams -- this doesn't apply to normal students): you are free to partake in (any of) the assignments individually, but not required to.