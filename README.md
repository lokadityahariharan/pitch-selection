# ⚾ Pitch Selection Engine

**What should the pitcher throw next, and where?**

An interactive pitch recommendation engine built on 2.16 million MLB pitches from the 2024–2026 seasons. Pick a pitcher, a batter, the count, outs, runners and the previous pitches of the at-bat. It scores every pitch in that pitcher's arsenal at every location by expected run value, ranks them, and shows where each one works best. You can then log the pitch and its result and keep going through the at-bat.

![Screenshot: pitch recommendation for a matchup](docs/screenshot.png)

## What it answers

- **Which pitch:** every pitch in the arsenal ranked by runs saved per 100 pitches, at the locations this pitcher actually hits in this count.
- **Where to throw it:** a 13-zone heat map (the standard Statcast zones, catcher's view) of the value of each pitch at each location.
- **Batter-specific scouting:** how much better or worse this hitter does against each pitch than an average hitter.
- **Habits vs. the optimum:** how often the pitcher actually throws each pitch in this count, compared with the model's ranking.
- **Sequencing:** how the previous pitch of the at-bat (type, height and result) changes what comes next.

## How to use it

The engine is built for **game planning before a series and reviewing at-bats afterwards**, not for calling pitches live.

**Scout a matchup.** Pick a pitcher and a batter, then step through the counts that decide at-bats: 0–2, 1–2, 2–2 and 3–2, with runners on and the bases empty. The choice matters far more late in counts: the gap between the best and worst pitch grows from about 0.8 runs per 100 at 0–0 to about 5 at 3–2. Turn it into a short plan, for example: "Ahead in the count, finish with the changeup down and away; keep the four-seamer out of the middle."

**Read the ranking, then the map.** The *Arsenal ranking* scores each pitch at the locations this pitcher actually reaches in this count. Click a row, or a pitch code above the zone, to see its heat map:
- the dashed box is the best spot the pitcher reaches at least 5% of the time;
- a dotted box (when shown) is the best zone overall, even if the pitcher rarely hits it.

**Check habits against the model.** The *Used* column and the *Habit check* note show how often the pitcher actually throws each pitch in this count to this side of the plate. Across 200 pitchers, the model's top pitch matched the pitcher's most-used pitch only 45% of the time, and those gaps are where the edges are.

**Know the hitter.** The scouting report says which pitch this batter handles better or worse than an average hitter.

**Walk through an at-bat.** Tap a zone to log the pitch you chose there, then pick the result. The count and the previous-pitch context update, and the sequencing note shows which pitches gain or lose after that pitch. This is the best way to replay a real at-bat and see where the pitch calls differed from the ranking. *Undo* and *New at-bat* reset it.

**Reading the numbers**
- Values are runs saved per 100 pitches; positive is good for the pitcher.
- Differences under about 0.5 are noise.
- The note under the outcome bar shows how much a strike, a ball and a home run are worth in the current situation. That's why high-leverage spots (full counts, runners on) show much bigger numbers.
- Players with fewer than 1,000 pitches thrown or seen are treated as league-average, apart from the pitcher's own velocity and movement.

**Share a situation.** The URL keeps the matchup, count, outs, runners and times through the order, so you can bookmark or send a specific spot.

**Don't throw the top pitch every time.** Hitters adjust. Use the ranking to tilt the mix toward the better pitches while still mixing.

## Data

Pitch-level [Statcast](https://baseballsavant.mlb.com/statcast_search) data for every regular-season and postseason game from March 2024 through October 2026, downloaded with [pybaseball](https://github.com/jldbc/pybaseball), with player names from the [Chadwick Bureau register](https://github.com/chadwickbureau/register). `pipeline/prepare.py` turns it into one row per pitch:

| Field | How it's derived |
| --- | --- |
| Pitch type | Statcast type; rare variants folded in (slurve → slider, slow curve → curveball, forkball → splitter, screwball → changeup). Eephus, knuckleballs and position-player pitches are dropped. |
| Location | Statcast zone 1–9 (in the zone) or 11–14 (outside), also mirrored for left-handed batters so inside / away mean the same thing for everyone |
| Situation | count, outs, runners, times through the order, platoon |
| Previous pitch | type, height and result of the prior pitch in the same plate appearance |
| Pitch shape | the pitcher's average velocity, induced vertical break, arm-side run and gap to their fastball for that pitch type that season |
| Outcome | ball, called strike, swinging strike, foul, hit-by-pitch or ball in play; for balls in play, out, single, extra-base hit or home run |
| Runs to end of inning | runs the batting team scored from this pitch to the end of the half-inning (builds the run-expectancy table) |
| Statcast run value | `delta_run_exp`, Statcast's own change in run expectancy on that pitch (used only as an independent check) |

Bunts, pitchouts, intentional balls and pitch-clock violations are dropped *after* the previous-pitch columns are built, so the sequence isn't broken.

## Model

Two multinomial logistic regressions (scikit-learn, L2-regularized):

1. **Result model:** P(ball, called strike, swinging strike, foul, HBP, in play).
2. **Contact model:** P(out, single, extra-base hit, home run | in play).

Features are readable strings such as `pt=SL|z=14|c=0-2` (a slider in zone 14 on 0–2) or `P=694973|pt=FF|v=hi` (one pitcher's elevated four-seamer). They cover:
- **Pitch × location × count**, and pitch × location × handedness.
- **Pitch shape** as numeric z-scores, so a pitcher with little history still gets credit for a 99 mph fastball or a big sweeper.
- **Sequencing:** previous pitch type → this pitch type, and change in eye level.
- **Base-out state** and **times through the order**.
- **Pitcher effects** (per pitch type, by height and side) and **batter effects** (per pitch group and zone, by count and platoon), for players with at least 1,000 pitches thrown or seen.

Recent seasons count more (2-year half-life).

**Run values** come from a run-expectancy table, RE(count, bases, outs): the average number of runs scored from that point to the end of the half-inning, 2024–2026 (innings 1–8, rare states smoothed toward RE24). Each outcome's value is the state it leads to minus the state it came from:
- A ball moves to the next count, and ball four forces runners (and a run with the bases loaded).
- Strike three adds an out, and with two outs it ends the inning.
- A two-strike foul changes nothing.
- A ball in play is worth the average runs that followed that result from that base-out state.

So a ball in a 3–2 count with the bases loaded and two outs is worth +0.86 runs to the hitter, and a strike is worth −0.91. The expected run value of a pitch is then

```
xRV(pitch, zone) = Σ_outcomes  P(outcome | pitch, zone, situation, players) · value(outcome | count, bases, outs)
```

and a pitch's ranking score averages xRV over where *this pitcher* puts that pitch to this side of the plate in this count. Their location history is shrunk toward the league and shifted by how locations move with the count. That way a pitch isn't credited with a perfect spot the pitcher can't command. The recommended spot is the best zone among those the pitcher reaches at least 5% of the time; the heat map also marks the best zone overall. The app shows **runs saved per 100 pitches** (−100 × xRV), so positive is good for the pitcher.

## Results

Trained on games through June 2026, tested on every game from July 2026 on (346,430 pitches, 59,696 balls in play), none of which the model saw:

**Outcome probabilities** (log loss, lower is better):

| | Result model | Contact model |
| --- | --- | --- |
| **This model** | **1.0892** | **0.8925** |
| Same model without previous-pitch features | 1.0915 | 0.8927 |
| Lookup table: pitch × zone × count × handedness | 1.1195 | 0.9096 |
| Lookup table: pitch × zone × count | 1.1426 | 0.9034 |
| Count only | 1.4886 | 0.9050 |

The model's average predicted rate for each result is within about one percentage point of what happened: balls 37.0% predicted vs 35.8% actual, called strikes 16.0% vs 16.2%, whiffs 12.1% vs 12.1%, fouls 17.7% vs 18.5%, and balls in play 16.9% vs 17.2%.

**Expected run value.** Test pitches were sorted into ten equal groups by predicted runs saved per 100 pitches (pitcher's view). For each group, the table compares the prediction with:
- the run value of what actually happened on the pitch (*Outcome*);
- the runs actually scored from that pitch to the end of the inning, minus the run expectancy before it (*Runs*, innings 1–8). This is a check against real runs with no run-value model involved.

| Group | Predicted | Outcome | Runs |
| --- | --- | --- | --- |
| 1 | +7.9 | +8.0 | +8.5 |
| 2 | +3.6 | +3.6 | +4.4 |
| 3 | +2.3 | +2.3 | +2.9 |
| 4 | +1.3 | +1.5 | +0.3 |
| 5 | +0.5 | +0.5 | +0.7 |
| 6 | -0.4 | -0.3 | -0.5 |
| 7 | -1.1 | -0.9 | -1.4 |
| 8 | -1.9 | -2.1 | -2.3 |
| 9 | -3.1 | -2.9 | -3.5 |
| 10 | -8.2 | -8.3 | -8.5 |

Predicted xRV has 3.5% lower squared error against what actually happened than a count / base / out average (0.05369 vs 0.05566). A pitch × zone × state lookup table does worse than that average (0.05643) because it spreads the data too thin. A single pitch is mostly noise, so the calibration above is the more meaningful check.

What the model says, across the 200 most-used pitchers against an average hitter:

- **The choice matters most late in counts.** The gap between a pitcher's best and worst pitch grows from 0.8 runs per 100 at 0–0 to 4.3 at 3–1 and 4.8 at 3–2.
- **With two strikes, the model wants more breaking balls and offspeed pitches than pitchers throw.** At 0–2 it recommends a non-fastball 82% of the time, while pitchers actually throw one 57% of the time. At 3–2 the split is 59% vs 37%. Part of that gap is probably strategic: if pitchers threw more two-strike breaking balls, hitters would start sitting on them.
- **The top pitch matches the pitcher's most-used pitch in that count 45% of the time.** Some of the other 55% is mixing, which is deliberate, but it's also where the engine finds edges.
- **Sequencing is real but small.** Adding the previous pitch improves the result model (log loss 1.0915 → 1.0892), but its effect on a recommendation is about ±0.1–0.2 runs per 100, much smaller than count or location. The clearest pattern: right after a foul, the same pitch again loses value relative to the rest of the arsenal (−0.12), while a different pitch from the same family gains (+0.19).

## Limitations

- **The data is observational.** Pitchers choose pitches for reasons the data can't see (the catcher's sign, what the hitter showed last at-bat), and hitters adjust. Always throwing the top-ranked pitch would let a hitter sit on it, so read the ranking as where the value is, not as a fixed pitch-calling rule.
- **Locations are outcomes, not intentions.** Statcast records where the pitch crossed the plate, not where the catcher set up. The ranking uses each pitcher's real location spread to account for command, but the heat map shows the value of *arriving* in a zone.
- **The zones are coarse.** Thirteen zones don't capture the difference between the edge of the plate and six inches off it.
- **The model is one-step.** It values each pitch by the immediate change in run expectancy (which already prices in the new count), but it doesn't plan a sequence several pitches ahead.

## Project layout

```
pipeline/
  download.py      fetch Statcast month by month + the Chadwick register into data/raw/
  prepare.py       raw Statcast → one clean row per pitch (data/processed/)
  model.py         features, pitch-shape scaling, run-value table, model wrapper
  build.py         evaluate on held-out games, train final models, export web/data/
  test_prepare.py  unit tests for outcome classes, zones, sequencing and run values
web/
  index.html, app.js, styles.css   the app (no build step)
  model.js         scores the exported coefficients in the browser
  data/            model.json, players.json, p/<id>.json (pitchers), b/<id>.json (batters)
test/
  model.test.mjs   checks the browser scoring matches Python
  vectors.json     test inputs + Python predictions (written by build.py)
```

## Run it

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python pipeline/download.py        # ~350 MB of Statcast, roughly an hour (gitignored)
python pipeline/prepare.py         # under a minute
python pipeline/build.py           # ~15 min; writes web/data/ and test/vectors.json
pytest pipeline                    # data-prep tests
node test/model.test.mjs           # JS ↔ Python parity

python3 -m http.server 8000 -d web # open http://localhost:8000
```

The app is fully static, so it deploys anywhere. On Vercel, set the root directory to `web` with no build command.

## Attribution

Statcast data is from [Baseball Savant](https://baseballsavant.mlb.com) (MLB Advanced Media). This is a non-commercial project not affiliated with MLB. Only model coefficients and aggregated pitcher tendencies are published here, not the raw pitch data. Player IDs and names come from the [Chadwick Bureau register](https://github.com/chadwickbureau/register) (ODC-By 1.0).

Built by [Lokaditya Hariharan](https://github.com/lokadityahariharan).
