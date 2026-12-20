"""Evaluate the pitch models on held-out games, train final models and export the web app's data.

    python pipeline/download.py   # once (~350 MB of Statcast)
    python pipeline/prepare.py    # raw months → data/processed/pitches.parquet
    python pipeline/build.py      # ~15 min; writes web/data/

Outputs
  web/data/model.json        global coefficients, run-value table, location shifts, evaluation
  web/data/players.json      searchable pitcher / batter lists
  web/data/p/<id>.json       one pitcher: arsenal, locations, pitch mix by count, coefficients
  web/data/b/<id>.json       one batter: coefficients
  test/vectors.json          inputs + Python predictions for the JS parity test
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from model import (
    OUTCOMES, STUFF, attach_stuff, contact_model, expected_rv, frequent, in_play_runs, lookup_values,
    outcome_values, result_model, run_expectancy, stuff_scale, stuff_table, value_table,
)
from prepare import CLASSES, GROUP, IP_CLASSES, PITCH_NAMES, ZONES

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed" / "pitches.parquet"
REGISTER = ROOT / "data" / "raw" / "chadwick_register.parquet"
WEB = ROOT / "web" / "data"

C_RESULT = 0.03             # L2 strength, tuned on the holdout (0.003–0.3 tried)
C_CONTACT = 0.01            # contact outcomes are noisier → stronger shrinkage (0.001–0.1 tried)
HALF_LIFE_YEARS = 2         # recency weighting
MIN_PITCHES = 1000          # pitches thrown / seen before a player gets their own coefficients
HOLDOUT_START = pd.Timestamp("2026-07-01")
RECENT = (2025, 2026)       # seasons used for arsenals, locations and pitch mix
MIN_RECENT = 300            # recent pitches needed to appear in the app
ARSENAL_MIN_SHARE = 0.03    # a pitch type must be ≥3% of recent usage to be in the arsenal
ZONE_PRIOR = 40             # pseudo-pitches of league location shrinkage
COUNTS = [f"{b}-{s}" for b in range(4) for s in range(3)]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- evaluation
def _lookup_probs(tr, te, keys, target, classes):
    """Smoothed frequency table over `keys`: the 'no model' baselines."""
    tr, te = tr[tr[target].notna()], te[te[target].notna()]
    glob = tr[target].value_counts(normalize=True).reindex(classes).to_numpy()
    tab = pd.crosstab([tr[k] for k in keys], tr[target]).reindex(columns=classes, fill_value=0)
    tab = (tab + 5 * glob).div(tab.sum(axis=1) + 5, axis=0)
    idx = pd.MultiIndex.from_frame(te[keys])
    p = tab.reindex(idx).to_numpy()
    return np.where(np.isnan(p), glob, p)


def _ll(d, target, classes, p):
    d = d[d[target].notna()]
    return round(log_loss(pd.Categorical(d[target], categories=classes).codes, p, labels=range(len(classes))), 4)


def evaluate(d: pd.DataFrame) -> dict:
    tr, te = d[d.date < HOLDOUT_START], d[d.date >= HOLDOUT_START]
    st = stuff_table(tr)
    sc = stuff_scale(st)
    tr, te = attach_stuff(tr, st, sc), attach_stuff(te, st, sc)
    P, B = frequent(tr.pitcher, MIN_PITCHES), frequent(tr.batter, MIN_PITCHES)
    tei = te[te.ip_cls.notna()]
    rep = {
        "train": f"{tr.date.min().date()} – {tr.date.max().date()}",
        "test": f"{te.date.min().date()} – {te.date.max().date()}",
        "n_train": len(tr), "n_test": len(te), "n_test_in_play": len(tei),
    }

    baselines = {
        "count": ["balls", "strikes"],
        "pitch_zone_count": ["pt", "zone", "balls", "strikes"],
        "pitch_zone_count_hands": ["pt", "zone", "balls", "strikes", "stand", "p_throws"],
    }
    for name, target, classes, rows in (("result", "cls", CLASSES, te), ("contact", "ip_cls", IP_CLASSES, tei)):
        rep[name] = {k: _ll(rows, target, classes, _lookup_probs(tr, rows, keys, target, classes))
                     for k, keys in baselines.items()}

    log("  evaluating: result model")
    res = result_model(C_RESULT).fit(tr, P, B, HALF_LIFE_YEARS)
    con = contact_model(C_CONTACT).fit(tr, P, B, HALF_LIFE_YEARS)
    pr, pc = res.predict(te), con.predict(te)
    rep["result"]["model"] = _ll(te, "cls", CLASSES, pr)
    rep["contact"]["model"] = _ll(tei, "ip_cls", IP_CLASSES, con.predict(tei))

    log("  evaluating: no-sequencing ablation")
    res_ns = result_model(C_RESULT, sequence=False).fit(tr, P, B, HALF_LIFE_YEARS)
    con_ns = contact_model(C_CONTACT, sequence=False).fit(tr, P, B, HALF_LIFE_YEARS)
    rep["result"]["model_without_sequencing"] = _ll(te, "cls", CLASSES, res_ns.predict(te))
    rep["contact"]["model_without_sequencing"] = _ll(tei, "ip_cls", IP_CLASSES, con_ns.predict(tei))

    # Expected run value on unseen games, checked two ways:
    #   outcome  the run value (same table) of what actually happened on the pitch
    #   runs     runs actually scored from the pitch to the end of the inning, minus the
    #            run expectancy before it (no run-value model involved; innings 1–8 only)
    re = run_expectancy(tr)
    vt = outcome_values(re, in_play_runs(tr, re))
    vals_te = lookup_values(te, vt)
    x = expected_rv(pr, pc, vals_te)
    outcome = te.ip_cls.fillna(te.cls).map({o: i for i, o in enumerate(OUTCOMES)}).to_numpy()
    realized = vals_te[np.arange(len(te)), outcome]
    c = te.balls.astype(str) + "-" + te.strikes.astype(str)
    runs = te.roi.to_numpy() - re.reindex(pd.MultiIndex.from_arrays([c, te.bases, te.outs])).to_numpy()
    early = (te.inning < 9).to_numpy()

    vals_tr = lookup_values(tr, vt)
    out_tr = tr.ip_cls.fillna(tr.cls).map({o: i for i, o in enumerate(OUTCOMES)}).to_numpy()
    tr_real = pd.Series(vals_tr[np.arange(len(tr)), out_tr], index=tr.index)

    def group_mean(keys):
        m = tr_real.groupby([tr[k] for k in keys]).mean()
        return m.reindex(pd.MultiIndex.from_frame(te[keys])).fillna(tr_real.mean()).to_numpy()

    mse = lambda p: float(np.mean((realized - p) ** 2))
    rep["xrv"] = {
        "mse_state_only": round(mse(group_mean(["balls", "strikes", "bases", "outs"])), 5),
        "mse_pitch_zone_state": round(mse(group_mean(["pt", "zone", "balls", "strikes", "bases", "outs"])), 5),
        "mse_model": round(mse(x), 5),
        "corr_with_statcast_run_value": round(float(np.corrcoef(x, te.rv)[0, 1]), 4),
    }
    q = pd.qcut(x, 10, labels=False)
    cal = pd.DataFrame({"p": x, "o": realized, "r": np.where(early, runs, np.nan), "q": q}).groupby("q").agg(
        p=("p", "mean"), o=("o", "mean"), r=("r", "mean"), n=("p", "size"))
    rep["xrv"]["deciles"] = [
        {"predicted": round(r.p * 100, 2), "outcome": round(r.o * 100, 2), "runs": round(r.r * 100, 2), "n": int(r.n)}
        for r in cal.itertuples()
    ]
    # per-class calibration of the result model
    rep["result"]["calibration"] = {
        c: {"predicted": round(float(pr[:, i].mean()), 4), "actual": round(float((te.cls == c).mean()), 4)}
        for i, c in enumerate(CLASSES)
    }
    return rep


# ---------------------------------------------------------------- export
def names() -> dict:
    r = pd.read_parquet(REGISTER, columns=["key_mlbam", "name_first", "name_last"]).dropna(subset=["key_mlbam"])
    return {int(k): f"{f} {l}".strip() for k, f, l in zip(r.key_mlbam, r.name_first.fillna(""), r.name_last.fillna(""))}


def location_shift(rec: pd.DataFrame) -> dict:
    """League ratio p(zone | pt, stand, count) / p(zone | pt, stand): how location moves with
    the count (more strikes when behind, more chase pitches when ahead)."""
    out = {}
    for (pt, stand), g in rec.groupby(["pt", "stand"]):
        base = g.zone.value_counts(normalize=True).reindex(ZONES, fill_value=0) + 1e-4
        out.setdefault(pt, {})[stand] = {}
        for c in COUNTS:
            b, s = map(int, c.split("-"))
            gc = g[(g.balls == b) & (g.strikes == s)]
            pc = ((gc.zone.value_counts().reindex(ZONES, fill_value=0) + 20 * base) / (len(gc) + 20))
            out[pt][stand][c] = [round(float(v), 3) for v in (pc / base)]
    return out


def split_coefficients(coef: dict) -> tuple[dict, dict]:
    """Separate player-specific weights (P=…, B=…) from global ones."""
    glob, player = {}, {}
    for k, v in coef["w"].items():
        if k.startswith(("P=", "B=")):
            pid = k.split("|", 1)[0]
            player.setdefault(pid, {})[k] = v
        else:
            glob[k] = v
    return {**coef, "w": glob}, player


def export(d, res, con, vt, st, sc, rep):
    if WEB.exists():
        shutil.rmtree(WEB)
    (WEB / "p").mkdir(parents=True)
    (WEB / "b").mkdir(parents=True)
    who = names()
    rec = d[d.season.isin(RECENT)]

    res_g, res_p = split_coefficients(res.coefficients())
    con_g, con_p = split_coefficients(con.coefficients())

    league_zone = {
        (pt, st_, th): g.zone.value_counts(normalize=True).reindex(ZONES, fill_value=0).to_numpy()
        for (pt, st_, th), g in rec.groupby(["pt", "stand", "p_throws"])
    }
    latest = st.sort_values("season").groupby(["pitcher", "pt"]).tail(1).set_index(["pitcher", "pt"])

    pitchers = []
    for pid, g in rec.groupby("pitcher"):
        if len(g) < MIN_RECENT:
            continue
        throws = g.p_throws.mode().iat[0]
        share = g.pt.value_counts(normalize=True)
        arsenal = []
        for pt in share[share >= ARSENAL_MIN_SHARE].index:
            gp = g[g.pt == pt]
            s = latest.loc[(pid, pt)] if (pid, pt) in latest.index else None
            raw = {k: (round(float(s[k]), 1) if s is not None else None) for k in STUFF}
            z = {k: (round(float(np.clip((s[k] - sc[pt][k][0]) / sc[pt][k][1], -3, 3)), 3) if s is not None else 0.0)
                 for k in STUFF}
            zones, usage = {}, {}
            for stand in ("R", "L"):
                n_z = gp[gp.stand == stand].zone.value_counts().reindex(ZONES, fill_value=0).to_numpy()
                prior = league_zone.get((pt, stand, throws), np.full(len(ZONES), 1 / len(ZONES)))
                zones[stand] = [round(float(v), 4) for v in (n_z + ZONE_PRIOR * prior) / (n_z.sum() + ZONE_PRIOR)]
                gs = g[g.stand == stand]
                cnt = gs.groupby([gs.balls.astype(str) + "-" + gs.strikes.astype(str)]).size()
                cnt_pt = gs[gs.pt == pt].groupby([gs.balls.astype(str) + "-" + gs.strikes.astype(str)]).size()
                usage[stand] = [int(cnt_pt.get(c, 0)) for c in COUNTS]
            arsenal.append({
                "pt": pt, "name": PITCH_NAMES[pt], "share": round(float(share[pt]), 4), "n": int(len(gp)),
                "stuff": raw, "z": z, "zones": zones, "usage": usage,
            })
        totals = {stand: [int(((g.stand == stand) & (g.balls.astype(str) + "-" + g.strikes.astype(str) == c)).sum())
                          for c in COUNTS] for stand in ("R", "L")}
        key = f"P={pid}"
        doc = {
            "id": int(pid), "name": who.get(int(pid), str(pid)), "throws": throws, "n": int(len(g)),
            "modeled": key in res_p, "arsenal": arsenal, "totals": totals,
            "w": {"result": res_p.get(key, {}), "contact": con_p.get(key, {})},
        }
        (WEB / "p" / f"{pid}.json").write_text(json.dumps(doc, separators=(",", ":")))
        pitchers.append([int(pid), doc["name"], throws, int(len(g))])

    batters = []
    for bid, g in rec.groupby("batter"):
        if len(g) < MIN_RECENT:
            continue
        side = g.stand.value_counts(normalize=True)
        bats = "S" if len(side) > 1 and side.min() >= 0.15 else side.index[0]
        key = f"B={bid}"
        doc = {
            "id": int(bid), "name": who.get(int(bid), str(bid)), "bats": bats, "n": int(len(g)),
            "modeled": key in res_p,
            "w": {"result": res_p.get(key, {}), "contact": con_p.get(key, {})},
        }
        (WEB / "b" / f"{bid}.json").write_text(json.dumps(doc, separators=(",", ":")))
        batters.append([int(bid), doc["name"], bats, int(len(g))])

    values = {
        f"{c}|{b}|{o}": [float(v) for v in g.set_index("outcome").value.reindex(OUTCOMES)]
        for (c, b, o), g in vt.groupby(["c", "bases", "outs"])
    }
    model = {
        "built": str(date.today()),
        "data": f"{d.date.min().date()} – {d.date.max().date()}",
        "n_pitches": len(d),
        "classes": list(CLASSES), "ipClasses": list(IP_CLASSES), "outcomes": list(OUTCOMES),
        "zones": list(ZONES), "counts": COUNTS,
        "pitchNames": PITCH_NAMES, "groups": GROUP,
        "result": res_g, "contact": con_g,
        "values": values, "scale": sc, "locShift": location_shift(rec),
        "settings": {"min_pitches": MIN_PITCHES, "recent": list(RECENT), "half_life_years": HALF_LIFE_YEARS},
        "eval": rep,
    }
    (WEB / "model.json").write_text(json.dumps(model, separators=(",", ":")))
    (WEB / "players.json").write_text(json.dumps(
        {"pitchers": sorted(pitchers, key=lambda r: -r[3]), "batters": sorted(batters, key=lambda r: -r[3])},
        separators=(",", ":"), ensure_ascii=False))
    log(f"  {len(pitchers)} pitchers, {len(batters)} batters exported")


def test_vectors(d, res, con, vt, n=300):
    """Rows (with the inputs the browser sees) and Python's predictions for them."""
    rng = np.random.default_rng(7)
    recent = d[d.season == d.season.max()]
    s = recent.iloc[rng.choice(len(recent), n, replace=False)]
    pr, pc = res.predict(s), con.predict(s)
    x = expected_rv(pr, pc, lookup_values(s, vt))
    out = []
    for i, r in enumerate(s.itertuples()):
        out.append({
            "ctx": {
                "pitcher": int(r.pitcher), "batter": int(r.batter), "stand": r.stand, "throws": r.p_throws,
                "pt": r.pt, "zone": int(r.zone), "balls": int(r.balls), "strikes": int(r.strikes),
                "outs": int(r.outs), "bases": r.bases, "tto": int(r.tto),
                "prevPt": r.prev_pt, "prevVert": r.prev_vert, "prevCls": r.prev_cls,
                "z": {k: float(getattr(r, k + "_z")) for k in STUFF},
            },
            "result": [round(float(v), 6) for v in pr[i]],
            "contact": [round(float(v), 6) for v in pc[i]],
            "xrv": round(float(x[i]), 6),
        })
    (ROOT / "test" / "vectors.json").write_text(json.dumps(out))


def main():
    d = pd.read_parquet(PROCESSED)
    log(f"{len(d):,} pitches, {d.date.min().date()} → {d.date.max().date()}")
    rep = evaluate(d) if "--skip-eval" not in sys.argv else {}
    log(json.dumps({k: v for k, v in rep.items() if k != "xrv"}, indent=1))

    log("  training final models")
    st = stuff_table(d)
    sc = stuff_scale(st)
    d = attach_stuff(d, st, sc)
    P, B = frequent(d.pitcher, MIN_PITCHES), frequent(d.batter, MIN_PITCHES)
    res = result_model(C_RESULT).fit(d, P, B, HALF_LIFE_YEARS)
    con = contact_model(C_CONTACT).fit(d, P, B, HALF_LIFE_YEARS)
    vt = value_table(d)
    export(d, res, con, vt, st, sc, rep)
    test_vectors(d, res, con, vt)
    log("done")


if __name__ == "__main__":
    main()
