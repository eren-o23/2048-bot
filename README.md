# How good can I get a 2048 bot?

I've sunk more hours into 2048 than I'd like to admit, and at some point I started wondering how a computer would play it. So this is a small side project to find out: build a bot that teaches itself the game, and see how far it can get.

**[Play it here](https://eren-o23.github.io/2048-bot/)**, or hit **Watch the bot** and let it play for you. The marks around the board show what the bot thinks of each move, so you can also use it as a (very honest) hint system.

## How far it got

The bot learned by playing 200,000 games against itself, which took about four and a half minutes on my laptop. After that:

- **Playing on instinct alone**, it reaches the 2048 tile in about 91% of games.
- **Thinking one move ahead**, that jumps to 99.5%.
- **Thinking two moves ahead**, it made 2048 in all 1,000 test games, got to 8192 in 63% of them, and made its first 16384.

| How it plays | Reaches 2048 | Reaches 4096 | Reaches 8192 | Average score |
|---|---|---|---|---|
| Instinct only | 90.7% | 58.3% | 0.9% | 50,500 |
| One move ahead | 99.5% | 93.4% | 24.1% | 83,200 |
| Web page: two ahead when crowded | 99.9% | 97.5% | 56.1% | 109,400 |
| Two moves ahead | 100% | 98.9% | 63.2% | 116,900 |

Each row is 1,000 games. Even with that 100%, a perfect record isn't really guaranteed, because sometimes the tiles just land badly and no strategy saves you. Anyone who's played knows the feeling.

Always looking two moves ahead is too slow for the browser, so the web page uses a mix. It looks two ahead only when the board gets crowded (4 or fewer empty spaces), which is when mistakes hurt most, and one ahead otherwise. That averages about 50 ms per move in Chrome and plays nearly as well as the full version. The thinking happens in a background thread, so the page never freezes.

## How it works, briefly

The bot doesn't know any 2048 strategy. Nobody told it "keep your big tile in the corner". It looks at small patterns on the board (rows, and 2×2 squares) and keeps a score for every arrangement of tiles in each one. It adds those up to judge how good a board is.

At first those scores are all zero, so it plays badly. After every move it checks how things actually turned out and nudges its scores a little toward reality. Scores that keep getting nudged the same way learn faster, and ones that flip-flop slow down (this trick, *temporal coherence*, took it from 84% to 91% on instinct alone). This is called temporal-difference (TD) learning, and the pattern idea is an *n-tuple network*. Both come from a 2014 paper by Szubert and Jaśkowski, *Temporal Difference Learning of N-Tuple Networks for the Game 2048*, who did this properly first. After a few thousand games it starts to look like it knows what it's doing. From what I've watched, it ends up stacking its big tiles along one edge without anyone telling it to, which is quite satisfying to see.

"Thinking ahead" means that before moving, it considers every place the next tile could pop up and how it would respond, then picks the move that works out best on average.

Everything is in Python. Training uses [Numba](https://numba.pydata.org) to make it fast. The web page runs the exact same `game.py` in your browser using [Pyodide](https://pyodide.org), which is why the first load takes a few seconds.

## Running it yourself

To play locally, run this in the repo folder, then open http://localhost:8000:

```sh
python3 -m http.server
```

To train your own bot or check the numbers:

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python train.py 200000 --method tc  # train (picks up from weights.bin if it's there)
.venv/bin/python evaluate.py 1000 0 1 2  # play 1,000 games at each lookahead depth
.venv/bin/python test_game.py          # quick check that the game rules are right
```

| File | What's in it |
|---|---|
| `game.py` | The game, the bot's brain and the lookahead |
| `train.py` | Self-play training |
| `evaluate.py` | Measures how often the bot wins |
| `index.html` | The web page |
| `worker.js` | Runs the Python bot in the background for the page |
| `weights.bin` | The trained bot (1.3 MB) |
