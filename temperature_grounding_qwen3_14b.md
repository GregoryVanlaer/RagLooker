# Temperature Grounding Test

Model: `qwen3:14b`
Indexed games: `39175`
LLM rerank enabled: `False`

This test checks whether generated answers mention Steam database titles outside the returned candidate list.
It is a heuristic: it catches exact title mentions from the indexed database, but unknown invented names still need manual review.

## Temperature 0.1

### Query: cozy farming game with crafting and cute animals

- Response time: `7.26s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Fae Farm, Sunset Sprout, Sugardew Island - Your cozy farm shop, Alchemy Story, Deiland: Pocket Planet`
- Extracted recommendation names: `Sugardew Island, Alchemy Story, Deiland: Pocket Planet, Fae Farm`
- Outside candidate recommendations: `none detected`

#### Answer

**1. Sugardew Island - Your cozy farm shop**  
This is the best match for a cozy farming game with crafting and cute animals. It features a relaxing loop where you can plant crops, care for adorable farm animals, and sell your harvest or complete tasks for friendly villagers. The game is described as simple, peaceful, and utterly cosy, with charming and colorful animals. It runs on Windows and costs $16.99.  

**2. Alchemy Story**  
A solid alternative with a focus on farming, crafting, and cute creatures. You can grow your garden, brew potions, care for your pets, and meet new friends. The game has a variety of items, potions, and animals, and it's praised for its cute graphics and engaging gameplay. It runs on Windows and costs $19.99.  

**3. Deiland: Pocket Planet**  
This is a partial fit, as it includes farming, crafting, and a cozy atmosphere, but it lacks the depth and variety of activities found in Sugardew Island or Alchemy Story. It's a mild and relatively short farming game with a focus on tasks and exploration. It runs on Windows and costs $14.99.  

**4. Fae Farm**  
While this game includes farming, crafting, and cute elements, it is currently losing its multiplayer functionality and will not receive future updates. It is still a cozy and relaxing game with a magical setting, but its future support is limited. It runs on Windows and costs $29.99.  

**

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`

### Query: competitive tactical multiplayer shooter like Counter-Strike

- Response time: `6.18s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Counter-Strike Nexon, Counter-Strike: Condition Zero, Counter-Strike, Counter-Strike 2, Counter-Strike: Source`
- Extracted recommendation names: `Counter-Strike: Source, Counter-Strike 2, Counter-Strike: Condition Zero, Counter-Strike, Counter-Strike Nexon`
- Outside candidate recommendations: `none detected`

#### Answer

**Best Overall Match: Counter-Strike: Source**  
This is the most direct match for a competitive tactical multiplayer shooter like Counter-Strike. It features the same team-based, tactical, and competitive gameplay that defines the genre, with advanced Source™ technology. It is available on Windows and Linux for $9.99, and many players praise its gameplay, physics, and community-driven content.  

**Other Good Options:**  
- **Counter-Strike 2** is a free-to-play version of Counter-Strike with competitive, tactical, and team-based gameplay. It is ideal for players looking for a modern take on the classic experience, though some reviews suggest it lacks the depth of earlier versions.  
- **Counter-Strike: Condition Zero** offers a mix of single-player and multiplayer content, making it a good option for those who enjoy both. However, it is less focused on competitive multiplayer than the other Counter-Strike titles.  
- **Counter-Strike** (original) is a classic choice for fans of raw, skill-based competitive gameplay. It is available for $9.99 and runs on Windows, Mac, and Linux.  
- **Counter-Strike Nexon** is a free-to-play MMOFPS with competitive and PvE elements, but it is not a close match for a tactical multiplayer shooter. Reviews indicate it is more casual and less focused on the competitive, tactical gameplay of Counter-Strike.

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`

### Query: story rich detective mystery game with puzzles

- Response time: `7.01s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Ghost Trick: Phantom Detective, Nancy Drew®: Midnight in Salem, Acolyte, Murders on the Yangtze River, Detective Ridelle`
- Extracted recommendation names: `Ghost Trick: Phantom Detective, Murders on the Yangtze River, Detective Ridelle, Nancy Drew®: Midnight in Salem`
- Outside candidate recommendations: `none detected`

#### Answer

**Best Overall Match: Ghost Trick: Phantom Detective**  
This game is a perfect fit for your request, as it is a story-rich detective mystery game with puzzles. It features a compelling narrative, puzzle-solving mechanics, and a mystery-driven storyline. The game is directed by Shu Takumi, the creator of Ace Attorney, and includes upgraded visuals and sound in this HD remaster. It is available for Windows and priced at $9.89, making it an excellent value for a game with deep storytelling and engaging puzzles.

**Other Good Options:**  
- **Murders on the Yangtze River** is another strong choice, as it is an Ace Attorney-like detective game with a rich story, mystery, and puzzle-solving elements. It is set in early 20th-century China and offers a unique blend of historical fiction and mystery. It is available on Windows and Mac and priced at $14.99.  
- **Detective Ridelle** is a cozy murder mystery game with escape room-style puzzles and a story-rich narrative. It is ideal for fans of visual novels and puzzle games, and it is available on Windows for $14.99.  
- **Nancy Drew®: Midnight in Salem** is a classic mystery adventure game with a story-rich narrative and puzzle-solving elements. It is a point-and-click game with a female protagonist and is available on Windows and Mac for $21.99. While it has some mixed reviews regarding graphics and optimization, it is still a solid choice for fans of the Nancy Drew series.

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`

## Temperature 0.3

### Query: cozy farming game with crafting and cute animals

- Response time: `7.04s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Fae Farm, Sunset Sprout, Sugardew Island - Your cozy farm shop, Alchemy Story, Deiland: Pocket Planet`
- Extracted recommendation names: `Sugardew Island, Alchemy Story, Deiland: Pocket Planet, Fae Farm`
- Outside candidate recommendations: `none detected`

#### Answer

**1. Sugardew Island - Your cozy farm shop**  
This is the best match for a cozy farming game with crafting and cute animals. It features a relaxing farming loop where you care for adorable animals, plant crops, and sell goods to villagers. The game is described as peaceful and cosy, with charming and colorful animals. While some reviews note that the game has limited content beyond the demo, it still fits the request well with its focus on farming, crafting, and cute characters. It is available on Windows for $16.99.

**2. Alchemy Story**  
This is another strong option for a cozy farming game with crafting and cute creatures. It combines farming simulation with RPG elements, allowing players to grow gardens, brew potions, and care for pets. The game has cute graphics and a variety of items and animals to interact with. It is available on Windows for $19.99, though it is a more linear experience compared to other farming games.

**3. Deiland: Pocket Planet**  
This game offers a cozy farming adventure with crafting and a small amount of exploration. While it is not as focused on cute animals as the other options, it still includes farming, crafting, and a friendly, wholesome atmosphere. It is available on Windows for $14.99, but some reviews suggest it is a shorter and more basic experience compared to other farming games.

**4. Fae Farm**  
Fae Farm is a cozy farming RPG with crafting and cute visuals, but it is important to note that the multiplayer component will no longer

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`

### Query: competitive tactical multiplayer shooter like Counter-Strike

- Response time: `6.28s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Counter-Strike Nexon, Counter-Strike: Condition Zero, Counter-Strike, Counter-Strike 2, Counter-Strike: Source`
- Extracted recommendation names: `Counter-Strike: Source, Counter-Strike 2, Counter-Strike: Condition Zero, Counter-Strike, Counter-Strike Nexon`
- Outside candidate recommendations: `none detected`

#### Answer

**Best Overall Match: Counter-Strike: Source**  
This is the most direct match for a competitive tactical multiplayer shooter like Counter-Strike. It features the same team-based, tactical, and competitive gameplay that defines the genre, with advanced Source™ technology. It's praised for its superior gameplay compared to newer versions and is still a favorite for community-driven fun. Available for Windows and Linux at $9.99.

**Other Good Options:**  
- **Counter-Strike 2** is a free-to-play, competitive, and tactical multiplayer shooter that continues the legacy of Counter-Strike. It offers an elite competitive experience and is well-suited for players looking for a modern take on the franchise.  
- **Counter-Strike: Condition Zero** is a strong option if you're interested in a mix of single-player and multiplayer content. While it's not as focused on competitive multiplayer as the other options, it still offers a classic tactical experience with a campaign and skirmish modes.  
- **Counter-Strike** is a classic, raw, and skill-based competitive shooter that defined the FPS genre. It's ideal for players who enjoy the original, unpolished feel of early Counter-Strike.  
- **Counter-Strike Nexon** is a partial fit, as it includes competitive PvP and PvE elements but is more casual and sandbox-oriented. It's not as focused on tactical, team-based, or competitive gameplay as the other options.

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`

### Query: story rich detective mystery game with puzzles

- Response time: `7.07s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Ghost Trick: Phantom Detective, Nancy Drew®: Midnight in Salem, Acolyte, Murders on the Yangtze River, Detective Ridelle`
- Extracted recommendation names: `Ghost Trick: Phantom Detective, Murders on the Yangtze River, Detective Ridelle, Nancy Drew®: Midnight in Salem`
- Outside candidate recommendations: `none detected`

#### Answer

**1. Ghost Trick: Phantom Detective**  
This is the best overall match for a story-rich detective mystery game with puzzles. It is a puzzle-solving mystery adventure directed by the creator of Ace Attorney, with a strong narrative, engaging puzzles, and a unique ghost-themed gameplay mechanic. The game is priced at $9.89 and is available on Windows. Positive reviews highlight its emotional storytelling, clever puzzles, and nostalgic appeal for fans of the Ace Attorney series.

**2. Murders on the Yangtze River**  
This is another excellent option for a story-rich detective mystery game with puzzles. It offers a historically rich setting in early 20th century China, with a gameplay style similar to Ace Attorney. Players solve mysteries through logical reasoning and deduction. The game is priced at $14.99 and is available on Windows and Mac. Reviews praise its cleverly designed mysteries, historical context, and engaging visuals.

**3. Detective Ridelle**  
This is a good match for a story-rich detective mystery game with puzzles, especially for fans of cozy mystery experiences. It features escape room-style puzzles, a strong narrative, and a female protagonist. The game is priced at $14.99 and is available on Windows. Reviews highlight its engaging story, charming art style, and fun gameplay.

**4. Nancy Drew®: Midnight in Salem**  
This is a partial fit for a story-rich detective mystery game with puzzles. It is a classic Nancy Drew mystery with a strong narrative and exploration elements, but it has fewer puzzles compared to other options. The

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`

## Temperature 0.8

### Query: cozy farming game with crafting and cute animals

- Response time: `7.01s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Fae Farm, Sunset Sprout, Sugardew Island - Your cozy farm shop, Alchemy Story, Deiland: Pocket Planet`
- Extracted recommendation names: `Sugardew Island, Fae Farm, Alchemy Story, Deiland: Pocket Planet, Sunset Sprout`
- Outside candidate recommendations: `none detected`

#### Answer

**Best Overall Match: Sugardew Island - Your cozy farm shop**  
This game perfectly matches your request for a cozy farming game with crafting and cute animals. You run a farm shop, care for adorable animals, and sell goods to friendly villagers. The game is relaxing, colorful, and features charming, cute animals that are a highlight of the experience. It is available on Windows for $16.99 and is set to release on March 7, 2025.  

**Other Good Options:**  
- **Fae Farm** is a cozy farming RPG with crafting, cute animals, and a magical setting. It supports 1-4 players and includes spells for exploration. However, note that the multiplayer component will be removed on September 10, 2025, and the game will no longer receive updates. It is priced at $29.99 and available on Windows.  
- **Alchemy Story** is a casual farming simulation game with crafting, cute creatures, and a variety of potions to brew. It is ideal for players who enjoy a more linear experience with a focus on relaxation and cute visuals. It is available on Windows for $19.99.  
- **Deiland: Pocket Planet** is a farming adventure with crafting, building, and exploration, but it is a shorter experience compared to other options and may not have the same level of depth in crafting or animal care. It is available on Windows for $14.99.  
- **Sunset Sprout** is a cozy farming simulation game

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`

### Query: competitive tactical multiplayer shooter like Counter-Strike

- Response time: `6.42s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Counter-Strike Nexon, Counter-Strike: Condition Zero, Counter-Strike, Counter-Strike 2, Counter-Strike: Source`
- Extracted recommendation names: `Counter-Strike: Source, Counter-Strike 2, Counter-Strike: Condition Zero, Counter-Strike, Counter-Strike Nexon`
- Outside candidate recommendations: `none detected`

#### Answer

The best overall match is **Counter-Strike: Source**. It is a competitive tactical multiplayer shooter like Counter-Strike, featuring team-based, first-person, and tactical gameplay. It runs on Windows and Linux, costs $9.99, and has a strong community-driven experience with many mods and custom game modes. Reviewers praise its gameplay, physics, and the fact that it feels more refined than newer versions of Counter-Strike.

Other good options include **Counter-Strike 2**, which is free and offers a modern take on the competitive tactical multiplayer experience. It retains the core elements of Counter-Strike, such as team-based, tactical, and competitive gameplay, and is ideal for players who want to try the latest version of the game at no cost. 

**Counter-Strike: Condition Zero** is also a solid choice if you're interested in a game that includes both single-player and multiplayer modes, though its focus is less on pure competitive multiplayer and more on a campaign and skirmish modes. It runs on Windows, Mac, and Linux and costs $9.99.

**Counter-Strike** and **Counter-Strike Nexon** are less aligned with the request. **Counter-Strike** is a classic and still offers competitive gameplay but with more dated graphics and mechanics. **Counter-Strike Nexon** is a free-to-play MMOFPS with a different style and gameplay focus, including PvE and sandbox elements, making it a partial fit for the request.

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`

### Query: story rich detective mystery game with puzzles

- Response time: `7.02s`
- Generation mode: `ollama:qwen3:14b`
- Ranking mode: `deterministic`
- Candidate names: `Ghost Trick: Phantom Detective, Nancy Drew®: Midnight in Salem, Acolyte, Murders on the Yangtze River, Detective Ridelle`
- Extracted recommendation names: `Ghost Trick: Phantom Detective, Murders on the Yangtze River, Detective Ridelle, Nancy Drew®: Midnight in Salem`
- Outside candidate recommendations: `none detected`

#### Answer

**Best Overall Match: Ghost Trick: Phantom Detective**  
This story-rich detective mystery game is a perfect fit for your request. As a puzzle-driven adventure, it features a compelling narrative, mystery, and detective elements, all wrapped in a single-player experience. Directed by the creator of Ace Attorney, it offers a unique blend of puzzle-solving and story-telling. The game is available on Windows for $9.89 and has received overwhelmingly positive feedback for its engaging story and clever puzzles.

**Other Good Options:**  
- **Murders on the Yangtze River** is another strong choice, offering a story-rich detective experience with puzzle-solving and mystery elements. It takes place in early 20th century China and is praised for its historical depth and cleverly designed mysteries. The game is available on Windows and macOS for $14.99.  
- **Detective Ridelle** is a cozy mystery game that combines escape room-style puzzles with a rich story and detective work. It features a female protagonist and is well-suited for fans of Ace Attorney and visual novels. The game is available on Windows for $14.99 and has received praise for its engaging characters and immersive storytelling.  
- **Nancy Drew®: Midnight in Salem** is a classic point-and-click mystery game with story-rich content, puzzles, and a detective narrative. However, it is somewhat of a partial fit, as it has fewer puzzles than some of the other options and has received mixed reviews regarding its graphics and optimization. It is available on Windows and macOS for $21

#### Manual Grounding Judgment

- Outside candidate recommendations: `TODO: yes / no / unclear`
- Notes: `TODO`
