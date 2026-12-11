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
| Two ahead when crowded | 99.9% | 97.5% | 56.1% | 109,400 |
| Two moves ahead | 100% | 98.9% | 63.2% | 116,900 |

Each row is 1,000 games. Even with that 100%, a perfect record isn't really guaranteed, because sometimes the tiles just land badly and no strategy saves you. Anyone who's played knows the feeling.

Always looking two moves ahead is too slow for the browser, so the web page uses a mix. It looks two ahead only when the board gets crowded (4 or fewer empty spaces), which is when mistakes hurt most, and one ahead otherwise. That plays nearly as well as the full version.

### A bigger brain

Next I gave it bigger patterns: groups of 6 squares instead of 4. Its memory grows from 1.3 MB to 268 MB. It took about 2 hours 45 minutes to play a million training games, and it was worth it:

| How it plays | Reaches 2048 | Reaches 8192 | Reaches 16384 | Reaches 32768 | Average score |
|---|---|---|---|---|---|
| Instinct only | 98.7% | 85.8% | 42.7% | 0% | 205,700 |
| One move ahead | 99.5% | 96.8% | 77.7% | 0% | 290,900 |
| Two moves ahead | 100% | 98.9% | 87.2% | 0.8% | 316,900 |
| Web page (squeezed, two ahead when crowded) | 98.6% | 93.9% | 77.0% | 0.4% | 286,100 |

On instinct alone it now beats the small bot thinking two moves ahead. And it made its first 32768 tiles: 8 of 1,000 games, which I didn't expect to see at all.

This is the bot on the web page now. 268 MB is a lot to download, so I squeezed it: each score gets rounded to fewer digits and the whole lot is compressed, which brings it down to 43 MB without making it play noticeably worse. (Squeezing harder, to 31 MB, made it fall apart: it went from reaching 16384 in 3 games out of 4 to 1 in 25.) You can play while it downloads, and your browser keeps a copy for next time. In Chrome on my laptop it thinks for about 30 ms per move, in a background thread, so the page never freezes. It does take a few hundred MB of memory, so older phones might struggle.

Two more experiments, both less exciting than I hoped:

- **A second brain for the endgame.** Once a 16384 tile shows up the board looks very different, so I gave the bot a separate set of scores for those boards and trained it for another 300,000 games (4 hours). Thinking two moves ahead, it reached 16384 in 89.8% of games (up from 87.2%) and averaged 324,100. That's better, but part of it is probably just the extra training, and 32768 stayed rare (4 games in 1,000).
- **Thinking three moves ahead.** To keep this fast enough, the bot only imagines a 2 appearing after the first move, never a 4. That shortcut turned out to cost more than the extra move was worth: 79.7% reached 16384, worse than two moves ahead, and the 1,000 games took over an hour and a half. Two moves ahead is the sweet spot.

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

For the bigger 6-cell bot, add `--net 6` when training (it saves to `weights6.bin`) and `--weights weights6.bin` when evaluating. It needs about 1 GB of free memory and a couple of hours. Then `.venv/bin/python pack.py` squeezes it into `weights6.bin.gz` for the web page.

| File | What's in it |
|---|---|
| `game.py` | The game, the bot's brain and the lookahead |
| `train.py` | Self-play training |
| `evaluate.py` | Measures how often the bot wins |
| `index.html` | The web page |
| `worker.js` | Runs the Python bot in the background for the page |
| `pack.py` | Squeezes the big bot down for the web page |
| `weights6.bin.gz` | The big bot the web page uses (43 MB) |
| `weights.bin` | The small bot (1.3 MB), what training and testing use unless you say otherwise |
