"""Features, models and run values for the pitch recommendation engine.

A pitch's expected run value (xRV, from the batting team's side; lower is better for the
pitcher) is

    xRV = Σ_k P(k) · V(k | count, bases, outs)

over outcomes k = ball, called strike, whiff, foul, HBP, and the four ball-in-play results
(out, single, extra-base hit, home run). Two multinomial logistic regressions give P(k):

  result model   P(ball | called | whiff | foul | hbp | in_play)
  contact model  P(out | single | xbh | hr | in play)

and V is the change in run expectancy that outcome causes from that count / base / out state
(RE estimated from how many runs actually scored after each state, 2024–2026).

Every feature is a readable string such as "P=669373|pt=SL|v=lo", optionally with a numeric
value. web/model.js rebuilds the same strings in the browser, so the two MUST stay in sync;
build.py exports test vectors that check this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from prepare import CLASSES, GROUP, HORIZ, IP_CLASSES, VERT

OUTCOMES = ("ball", "called", "whiff", "foul", "hbp") + IP_CLASSES
STUFF = ("velo", "ivb", "hb", "dv")
STUFF_MIN = 30           # pitches of a type in a season before its averages are used


# ---------------------------------------------------------------- features
def templates(d: pd.DataFrame, pitchers: set, batters: set, sequence: bool = True) -> list[tuple[pd.Series, pd.Series | None]]:
    """[(feature-name Series, value Series or None for 1.0)] for every row of d.

    Name entries that are None/NaN mean "feature absent" (e.g. a pitcher without enough
    pitches to get their own coefficients). sequence=False drops the previous-pitch
    features (used to measure how much sequencing adds).
    """
    c = d.balls.astype(str) + "-" + d.strikes.astype(str)
    pt, grp, zone, bz = d.pt, d.grp, d.zone.astype(str), d.bz.astype(str)
    vert, horiz = d.bz.map(VERT), d.bz.map(HORIZ)
    plat = np.where(d.stand.eq(d.p_throws), "same", "opp")
    same = np.where(d.prev_pt.eq(d.pt), "1", "0")
    P = d.pitcher.where(d.pitcher.isin(pitchers)).astype("Int64").astype(str)
    B = d.batter.where(d.batter.isin(batters)).astype("Int64").astype(str)
    has_p, has_b = P.ne("<NA>"), B.ne("<NA>")

    out = [
        ("c=" + c, None),
        ("pt=" + pt, None),
        ("pt=" + pt + "|c=" + c, None),
        ("pt=" + pt + "|pl=" + plat, None),
        ("z=" + zone + "|c=" + c + "|st=" + d.stand, None),
        ("pt=" + pt + "|z=" + zone + "|st=" + d.stand + "|th=" + d.p_throws, None),
        ("pt=" + pt + "|z=" + zone + "|c=" + c, None),
        ("o=" + d.outs.astype(str) + "|b=" + d.bases, None),
        ("tto=" + d.tto.astype(str) + "|g=" + grp, None),
    ]
    if sequence:  # what came before this pitch in the at-bat
        out += [
            ("seq=" + d.prev_pt + ">" + pt, None),
            ("seqv=" + d.prev_grp + ">" + grp + "|" + d.prev_vert + ">" + vert, None),
            ("prev=" + d.prev_cls + "|same=" + same + "|g=" + grp, None),
        ]
    # stuff: the pitcher's average velocity / movement for this pitch type (z-scored by type)
    for s in STUFF:
        out.append((s + "|pt=" + pt, d[s + "_z"]))
    out.append(("ivb|pt=" + pt + "|v=" + vert, d["ivb_z"]))
    # pitcher- and batter-specific effects
    out += [
        (("P=" + P + "|pt=" + pt).where(has_p), None),
        (("P=" + P + "|pt=" + pt + "|v=" + vert).where(has_p), None),
        (("P=" + P + "|pt=" + pt + "|h=" + horiz).where(has_p), None),
        (("B=" + B + "|g=" + grp).where(has_b), None),
        (("B=" + B + "|g=" + grp + "|bz=" + bz).where(has_b), None),
        (("B=" + B + "|c=" + c).where(has_b), None),
        (("B=" + B + "|th=" + d.p_throws).where(has_b), None),
    ]
    return out


class Vectorizer:
    """Maps template outputs to a sparse matrix. Vocabulary is fixed at fit time."""

    def fit(self, tpl):
        names = pd.concat([n.dropna() for n, _ in tpl], ignore_index=True)
        self.vocab = pd.Index(pd.unique(names))
        return self

    def transform(self, tpl) -> sp.csr_matrix:
        n = len(tpl[0][0])
        rows, cols, vals = [], [], []
        for names, values in tpl:
            idx = self.vocab.get_indexer(names.fillna("\0").to_numpy())
            ok = idx >= 0
            rows.append(np.flatnonzero(ok))
            cols.append(idx[ok])
            vals.append(np.ones(ok.sum()) if values is None else values.to_numpy(dtype=float)[ok])
        return sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, len(self.vocab)),
        )


# ---------------------------------------------------------------- stuff
def stuff_table(d: pd.DataFrame) -> pd.DataFrame:
    """Per (pitcher, season, pt): pitch count and average velocity / movement, plus the
    velocity gap to the pitcher's primary fastball that season."""
    t = d.groupby(["pitcher", "season", "pt"]).agg(
        n=("speed", "size"), velo=("speed", "mean"), ivb=("ivb", "mean"), hb=("hb", "mean")
    ).reset_index()
    fb = t[t.pt.map(GROUP).eq("F")].sort_values("n").groupby(["pitcher", "season"]).tail(1)
    t = t.merge(fb[["pitcher", "season", "velo"]].rename(columns={"velo": "fb_velo"}), how="left")
    t["dv"] = (t.velo - t.fb_velo.fillna(t.velo))
    return t[t.n >= STUFF_MIN].drop(columns="fb_velo")


def stuff_scale(table: pd.DataFrame) -> dict:
    """Mean / sd of each stuff metric per pitch type (pitch-weighted)."""
    out = {}
    for pt, g in table.groupby("pt"):
        w = g.n.to_numpy()
        out[pt] = {}
        for s in STUFF:
            m = np.average(g[s], weights=w)
            sd = np.sqrt(np.average((g[s] - m) ** 2, weights=w)) or 1.0
            out[pt][s] = [round(float(m), 3), round(float(sd), 3)]
    return out


def attach_stuff(d: pd.DataFrame, table: pd.DataFrame, scale: dict) -> pd.DataFrame:
    """Add <metric>_z columns: the pitcher's same-season averages for that pitch type, else
    the most recent earlier season, else league average (z = 0)."""
    d = d.copy()
    t = table.sort_values("season")
    key = ["pitcher", "pt"]
    left = d[key + ["season"]].reset_index().sort_values("season")
    m = pd.merge_asof(left, t, on="season", by=key, direction="backward").set_index("index").reindex(d.index)
    for s in STUFF:
        mu = d.pt.map({p: v[s][0] for p, v in scale.items()})
        sd = d.pt.map({p: v[s][1] for p, v in scale.items()})
        d[s + "_z"] = ((m[s] - mu) / sd).clip(-3, 3).fillna(0.0).round(3)
    return d


# ---------------------------------------------------------------- run values
COUNTS = [f"{b}-{s}" for b in range(4) for s in range(3)]
BASES = ["000", "100", "010", "001", "110", "101", "011", "111"]


def walk(bases: str) -> tuple[str, int]:
    """Bases after a walk / HBP (forced runners only) and runs forced in."""
    b1, b2, b3 = bases
    if b1 == "0":
        return "1" + b2 + b3, 0
    if b2 == "0":
        return "11" + b3, 0
    if b3 == "0":
        return "111", 0
    return "111", 1


def _grid():
    return pd.MultiIndex.from_product([COUNTS, BASES, [0, 1, 2]], names=["c", "bases", "outs"])


def run_expectancy(d: pd.DataFrame, k: float = 100.0) -> pd.Series:
    """RE(count, bases, outs): average runs scored from this pitch to the end of the half-inning.

    Innings 9+ are left out (walk-offs cut innings short). Rare states are shrunk toward
    RE24(bases, outs) plus the average count effect for that number of outs."""
    d = d[d.inning < 9]
    c = d.balls.astype(str) + "-" + d.strikes.astype(str)
    first = c.eq("0-0")
    re24 = d[first].groupby(["bases", "outs"]).roi.mean()
    base = re24.reindex(pd.MultiIndex.from_arrays([d.bases, d.outs])).to_numpy()
    cadj = pd.Series(d.roi.to_numpy() - base).groupby([c.to_numpy(), d.outs.to_numpy()]).mean()
    fine = d.roi.groupby([c, d.bases, d.outs]).agg(["sum", "size"]).reindex(_grid(), fill_value=0)
    g = _grid().to_frame(index=False)
    prior = re24.reindex(pd.MultiIndex.from_frame(g[["bases", "outs"]])).to_numpy() + \
        cadj.reindex(pd.MultiIndex.from_frame(g[["c", "outs"]])).to_numpy()
    return pd.Series((fine["sum"].to_numpy() + k * prior) / (fine["size"].to_numpy() + k), index=_grid())


def in_play_runs(d: pd.DataFrame, re: pd.Series, k: float = 30.0) -> pd.Series:
    """A(result, bases, outs): average runs from the pitch to the end of the half-inning when the
    ball is put in play with that result (doesn't depend on the count once the ball is in play).
    Rare cells are shrunk toward RE24 plus that result's average gain for that number of outs."""
    d = d[(d.inning < 9) & d.ip_cls.notna()]
    re24 = re.xs("0-0", level="c")
    gain = d.roi.to_numpy() - re24.reindex(pd.MultiIndex.from_arrays([d.bases, d.outs])).to_numpy()
    gain = pd.Series(gain).groupby([d.ip_cls.to_numpy(), d.outs.to_numpy()]).mean()
    fine = d.roi.groupby([d.ip_cls, d.bases, d.outs]).agg(["sum", "size"])
    idx = pd.MultiIndex.from_product([IP_CLASSES, BASES, [0, 1, 2]], names=["ip", "bases", "outs"])
    fine = fine.reindex(idx, fill_value=0)
    g = idx.to_frame(index=False)
    prior = re24.reindex(pd.MultiIndex.from_frame(g[["bases", "outs"]])).to_numpy() + \
        gain.reindex(pd.MultiIndex.from_frame(g[["ip", "outs"]])).to_numpy()
    return pd.Series((fine["sum"].to_numpy() + k * prior) / (fine["size"].to_numpy() + k), index=idx)


def outcome_values(re: pd.Series, ip: pd.Series) -> pd.DataFrame:
    """Run value of each outcome in each count / base / out state, from the batting side:
    RE(state after) + runs scored − RE(state before)."""
    rows = []
    for c, bases, outs in _grid():
        b, s = map(int, c.split("-"))
        now = re[(c, bases, outs)]
        nb, forced = walk(bases)
        walk_v = forced + re[("0-0", nb, outs)] - now
        ball = walk_v if b == 3 else re[(f"{b + 1}-{s}", bases, outs)] - now
        if s == 2:
            strike = (0.0 if outs == 2 else re[("0-0", bases, outs + 1)]) - now
        else:
            strike = re[(f"{b}-{s + 1}", bases, outs)] - now
        foul = 0.0 if s == 2 else strike
        vals = {"ball": ball, "called": strike, "whiff": strike, "foul": foul, "hbp": walk_v}
        vals.update({e: ip[(e, bases, outs)] - now for e in IP_CLASSES})
        rows += [{"outcome": o, "c": c, "bases": bases, "outs": outs, "value": round(float(vals[o]), 4)} for o in OUTCOMES]
    return pd.DataFrame(rows)


def value_table(d: pd.DataFrame) -> pd.DataFrame:
    re = run_expectancy(d)
    return outcome_values(re, in_play_runs(d, re))


def lookup_values(d: pd.DataFrame, vt: pd.DataFrame) -> np.ndarray:
    """(n_rows, len(OUTCOMES)) run value of each outcome in each row's state."""
    wide = vt.pivot_table(index=["c", "bases", "outs"], columns="outcome", values="value")[list(OUTCOMES)]
    c = d.balls.astype(str) + "-" + d.strikes.astype(str)
    idx = pd.MultiIndex.from_arrays([c, d.bases, d.outs])
    return wide.reindex(idx).to_numpy()


# ---------------------------------------------------------------- models
def recency_weights(dates: pd.Series, half_life_years: float | None) -> np.ndarray:
    if not half_life_years:
        return np.ones(len(dates))
    age = (dates.max() - dates).dt.days.to_numpy() / 365.25
    return 0.5 ** (age / half_life_years)


class OutcomeModel:
    """Multinomial logistic regression over a fixed list of classes."""

    def __init__(self, target: str, classes: tuple, C: float, sequence: bool = True):
        self.target, self.classes, self.C, self.sequence = target, classes, C, sequence

    def rows(self, d):
        return d[d[self.target].notna()]

    def fit(self, d, pitchers, batters, half_life_years=None):
        d = self.rows(d)
        self.pitchers, self.batters = pitchers, batters
        tpl = templates(d, pitchers, batters, self.sequence)
        self.vec = Vectorizer().fit(tpl)
        X = self.vec.transform(tpl)
        y = pd.Categorical(d[self.target], categories=self.classes).codes
        self.clf = LogisticRegression(C=self.C, max_iter=3000, tol=1e-5)
        self.clf.fit(X, y, sample_weight=recency_weights(d.date, half_life_years))
        return self

    def predict(self, d) -> np.ndarray:
        """(n, len(classes)) probabilities, columns in self.classes order."""
        X = self.vec.transform(templates(d, self.pitchers, self.batters, self.sequence))
        p = self.clf.predict_proba(X)
        out = np.zeros((len(d), len(self.classes)))
        out[:, self.clf.classes_] = p
        return out

    def coefficients(self, digits=4, min_abs=1e-4) -> dict:
        """{"b": [intercept per class], "w": {feature: [coef per class]}}, small ones dropped."""
        W = np.zeros((len(self.classes), len(self.vec.vocab)))
        b = np.zeros(len(self.classes))
        W[self.clf.classes_] = self.clf.coef_
        b[self.clf.classes_] = self.clf.intercept_
        keep = np.abs(W).max(axis=0) >= min_abs
        return {
            "classes": list(self.classes),
            "b": [round(float(x), digits) for x in b],
            "w": {n: [round(float(x), digits) for x in W[:, j]]
                  for j, n in enumerate(self.vec.vocab) if keep[j]},
        }


def result_model(C, sequence=True):
    return OutcomeModel("cls", CLASSES, C, sequence)


def contact_model(C, sequence=True):
    return OutcomeModel("ip_cls", IP_CLASSES, C, sequence)


def expected_rv(p_result: np.ndarray, p_contact: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Combine the two models with the state values into xRV per row."""
    p = np.hstack([p_result[:, :5], p_result[:, 5:6] * p_contact])  # columns in OUTCOMES order
    return (p * values).sum(axis=1)


def frequent(s: pd.Series, n: int) -> set:
    vc = s.value_counts()
    return set(vc[vc >= n].index)
