"""Turn raw Statcast months into one clean row per pitch (data/processed/pitches.parquet).

Each row carries what a pitcher knows *before* throwing (count, base-out state, times
through the order, the previous pitch of the at-bat) plus what happened:

  cls     ball | called | whiff | foul | hbp | in_play
  ip_cls  out | single | xbh | hr        (only for balls in play)
  rv      Statcast delta_run_exp: change in the batting team's run expectancy
  roi     runs the batting team scores from this pitch to the end of the half-inning

Bunts, pitchouts, intentional balls, pitch-clock violations and unusual pitch types
(eephus, knuckleball, position-player lobs) are dropped *after* the previous-pitch
columns are built, so sequencing context is never lost.

    python pipeline/prepare.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "statcast"
OUT = ROOT / "data" / "processed" / "pitches.parquet"

COLUMNS = [
    "game_pk", "game_date", "game_type", "at_bat_number", "pitch_number", "pitcher", "batter",
    "stand", "p_throws", "pitch_type", "release_speed", "pfx_x", "pfx_z", "zone",
    "balls", "strikes", "outs_when_up", "on_1b", "on_2b", "on_3b", "n_thruorder_pitcher",
    "inning", "inning_topbot", "bat_score", "post_bat_score",
    "description", "events", "des", "delta_run_exp",
]

# Canonical pitch types. Rare variants fold into their closest common type.
PITCH_TYPES = {
    "FF": "FF", "SI": "SI", "FC": "FC", "SL": "SL", "ST": "ST", "SV": "SL",
    "CU": "CU", "KC": "KC", "CS": "CU", "CH": "CH", "SC": "CH", "FS": "FS", "FO": "FS",
}
PITCH_NAMES = {
    "FF": "Four-seam", "SI": "Sinker", "FC": "Cutter", "SL": "Slider", "ST": "Sweeper",
    "CU": "Curveball", "KC": "Knuckle curve", "CH": "Changeup", "FS": "Splitter",
}
GROUP = {"FF": "F", "SI": "F", "FC": "F", "SL": "B", "ST": "B", "CU": "B", "KC": "B", "CH": "O", "FS": "O"}

RESULT = {
    "ball": "ball", "blocked_ball": "ball",
    "called_strike": "called",
    "swinging_strike": "whiff", "swinging_strike_blocked": "whiff", "foul_tip": "whiff",
    "foul": "foul",
    "hit_by_pitch": "hbp",
    "hit_into_play": "in_play",
}
CLASSES = ("ball", "called", "whiff", "foul", "hbp", "in_play")
IP_CLASSES = ("out", "single", "xbh", "hr")
IN_PLAY = {"single": "single", "double": "xbh", "triple": "xbh", "home_run": "hr"}

ZONES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)
# Statcast zones are drawn from the catcher's view: columns 1/4/7 and zones 11/13 are on the
# third-base side, i.e. inside to a right-handed batter. Mirroring for lefties gives a
# batter-relative zone ("bz") where 1/4/7/11/13 are always inside.
MIRROR = {1: 3, 2: 2, 3: 1, 4: 6, 5: 5, 6: 4, 7: 9, 8: 8, 9: 7, 11: 12, 12: 11, 13: 14, 14: 13}
VERT = {1: "hi", 2: "hi", 3: "hi", 4: "mid", 5: "mid", 6: "mid", 7: "lo", 8: "lo", 9: "lo",
        11: "chase_hi", 12: "chase_hi", 13: "chase_lo", 14: "chase_lo"}
HORIZ = {1: "in", 4: "in", 7: "in", 2: "mid", 5: "mid", 8: "mid", 3: "away", 6: "away", 9: "away",
         11: "chase_in", 13: "chase_in", 12: "chase_away", 14: "chase_away"}


def batter_zone(zone: int, stand: str) -> int:
    return zone if stand == "R" else MIRROR[zone]


def classify(description: pd.Series, events: pd.Series, des: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(cls, ip_cls). cls is NaN for pitches that are excluded (bunts, pitchouts, ...)."""
    cls = description.map(RESULT)
    bunt = des.fillna("").str.contains("bunt", case=False) | events.isin(["sac_bunt", "catcher_interf"])
    cls = cls.where(~(cls.eq("in_play") & bunt))
    ip = events.map(IN_PLAY).fillna("out").where(cls.eq("in_play"))
    return cls, ip


def bases_code(on_1b, on_2b, on_3b) -> pd.Series:
    return on_1b.notna().astype(int).astype(str) + on_2b.notna().astype(int).astype(str) + on_3b.notna().astype(int).astype(str)


def load_raw() -> pd.DataFrame:
    files = [f for f in sorted(RAW.glob("*.parquet")) if pq.read_metadata(f).num_rows > 0]
    return pd.concat([pd.read_parquet(f, columns=COLUMNS) for f in files], ignore_index=True)


def build(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[~raw.game_type.isin(["S", "E"])].copy()
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"], kind="stable")
    df["cls"], df["ip_cls"] = classify(df.description, df.events, df.des)
    df["pt"] = df.pitch_type.map(PITCH_TYPES)

    # Runs scored from here to the end of the half-inning (for the run-expectancy table).
    half = [df.game_pk, df.inning, df.inning_topbot]
    df["roi"] = df.groupby(half, sort=False).post_bat_score.transform("max") - df.bat_score

    # Previous pitch in the same plate appearance (built before any rows are dropped).
    pa = [df.game_pk, df.at_bat_number]
    first = df.groupby(pa, sort=False).cumcount().eq(0)
    df["prev_pt"] = df.groupby(pa, sort=False).pt.shift(1).fillna("UN").where(~first, "none")
    df["prev_zone"] = df.groupby(pa, sort=False).zone.shift(1)
    df["prev_cls"] = df.groupby(pa, sort=False).cls.shift(1).fillna("other").where(~first, "none")

    keep = (
        df.cls.notna() & df.pt.notna() & df.zone.notna() & df.delta_run_exp.notna()
        & df.balls.between(0, 3) & df.strikes.between(0, 2) & df.roi.notna()
    )
    df = df[keep].copy()

    zone = df.zone.astype(int)  # nullable Int64 → plain int
    df["zone"] = zone
    df["bz"] = zone.where(df.stand.eq("R"), zone.map(MIRROR))
    df["grp"] = df.pt.map(GROUP)
    df["prev_pt"] = df.prev_pt.where(df.prev_pt.isin(list(GROUP) + ["none"]), "UN")
    df["prev_grp"] = df.prev_pt.map(GROUP).fillna(df.prev_pt.where(df.prev_pt.eq("none"), "UN"))
    pz = df.prev_zone.astype("float").where(df.prev_zone.isin(ZONES))
    prev_bz = pz.where(df.stand.eq("R"), pz.map(MIRROR))
    df["prev_vert"] = prev_bz.map(VERT).fillna("none")
    df["prev_cls"] = df.prev_cls.replace({"hbp": "other", "in_play": "other"})

    out = pd.DataFrame({
        "date": pd.to_datetime(df.game_date),
        "season": pd.to_datetime(df.game_date).dt.year.astype(int),
        "postseason": df.game_type.ne("R"),
        "game_pk": df.game_pk.astype(int),
        "pitcher": df.pitcher.astype(int),
        "batter": df.batter.astype(int),
        "stand": df.stand, "p_throws": df.p_throws,
        "pt": df.pt, "grp": df.grp,
        "zone": df.zone, "bz": df.bz,
        "balls": df.balls.astype(int), "strikes": df.strikes.astype(int),
        "outs": df.outs_when_up.astype(int),
        "bases": bases_code(df.on_1b, df.on_2b, df.on_3b),
        "tto": df.n_thruorder_pitcher.fillna(1).clip(upper=3).astype(int),
        "prev_pt": df.prev_pt, "prev_grp": df.prev_grp, "prev_vert": df.prev_vert, "prev_cls": df.prev_cls,
        "cls": df.cls, "ip_cls": df.ip_cls,
        "rv": df.delta_run_exp.astype(float),
        "roi": df.roi.astype(int),
        "inning": df.inning.astype(int),
        "speed": df.release_speed.astype(float),
        # movement in inches; horizontal is signed so positive = arm side for either hand
        "ivb": df.pfx_z.astype(float) * 12,
        "hb": df.pfx_x.astype(float) * 12 * np.where(df.p_throws.eq("R"), -1, 1),
    })
    return out.reset_index(drop=True)


def main():
    raw = load_raw()
    print(f"raw pitches: {len(raw):,}")
    df = build(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT)
    print(f"kept: {len(df):,}  →  {OUT.relative_to(ROOT)}")
    print(df.cls.value_counts(normalize=True).round(4).to_string())
    print(df.ip_cls.value_counts(normalize=True).round(4).to_string())


if __name__ == "__main__":
    main()
