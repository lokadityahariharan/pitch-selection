import numpy as np
import pandas as pd
import pytest

from model import BASES, COUNTS, expected_rv, outcome_values, walk
from prepare import IP_CLASSES
from prepare import MIRROR, VERT, batter_zone, build, classify


def raw_pa(pitches, game_pk=1, ab=1, stand="R", p_throws="R", **extra):
    """A plate appearance as raw Statcast rows: pitches = [(pitch_type, zone, description, events)]."""
    rows = []
    balls = strikes = 0
    for i, (pt, zone, desc, ev) in enumerate(pitches, start=1):
        rows.append({
            "game_pk": game_pk, "game_date": "2026-05-01", "game_type": "R", "at_bat_number": ab,
            "pitch_number": i, "pitcher": 10, "batter": 20, "stand": stand, "p_throws": p_throws,
            "pitch_type": pt, "release_speed": 95.0, "pfx_x": -0.5, "pfx_z": 1.2, "zone": zone,
            "balls": balls, "strikes": strikes, "outs_when_up": 1, "on_1b": 99, "on_2b": None, "on_3b": None,
            "n_thruorder_pitcher": 2, "description": desc, "events": ev, "des": "", "delta_run_exp": 0.01,
            "inning": 1, "inning_topbot": "Top", "bat_score": 0, "post_bat_score": 0,
            **extra,
        })
        if desc in ("ball", "blocked_ball"):
            balls += 1
        elif desc in ("called_strike", "swinging_strike", "foul_tip") or (desc == "foul" and strikes < 2):
            strikes = min(strikes + 1, 2)
    return pd.DataFrame(rows)


@pytest.mark.parametrize("desc, ev, cls, ip", [
    ("ball", None, "ball", None),
    ("blocked_ball", None, "ball", None),
    ("called_strike", None, "called", None),
    ("swinging_strike_blocked", None, "whiff", None),
    ("foul_tip", None, "whiff", None),
    ("foul", None, "foul", None),
    ("hit_by_pitch", "hit_by_pitch", "hbp", None),
    ("hit_into_play", "single", "in_play", "single"),
    ("hit_into_play", "triple", "in_play", "xbh"),
    ("hit_into_play", "home_run", "in_play", "hr"),
    ("hit_into_play", "grounded_into_double_play", "in_play", "out"),
    ("hit_into_play", "field_error", "in_play", "out"),
    ("foul_bunt", None, None, None),
    ("automatic_ball", None, None, None),
    ("pitchout", None, None, None),
])
def test_classify(desc, ev, cls, ip):
    c, i = classify(pd.Series([desc]), pd.Series([ev]), pd.Series([""]))
    assert (c[0] if pd.notna(c[0]) else None) == cls
    assert (i[0] if pd.notna(i[0]) else None) == ip


def test_bunts_in_play_are_dropped():
    c, _ = classify(pd.Series(["hit_into_play", "hit_into_play"]), pd.Series(["single", "sac_bunt"]),
                    pd.Series(["Smith bunt singles", "Smith sacrifice bunts"]))
    assert c.isna().all()


def test_zone_mirroring_for_lefties():
    # 11 is up-and-inside to a righty (catcher's left); for a lefty the same quadrant is 12.
    assert batter_zone(11, "R") == 11
    assert batter_zone(12, "L") == 11
    assert batter_zone(7, "L") == 9
    assert all(MIRROR[MIRROR[z]] == z for z in MIRROR)
    assert VERT[MIRROR[1]] == VERT[1]


def test_previous_pitch_and_dropped_rows():
    pa = raw_pa([
        ("FF", 2, "called_strike", None),
        (None, None, "automatic_ball", None),     # pitch-clock ball: dropped, but sequencing continues
        ("SL", 14, "swinging_strike", None),
        ("CH", 13, "hit_into_play", "single"),
    ])
    out = build(pa)
    assert list(out.pt) == ["FF", "SL", "CH"]
    assert list(out.prev_pt) == ["none", "UN", "SL"]
    assert list(out.prev_cls) == ["none", "other", "whiff"]
    # SL in zone 14 to a RHB is down-and-away (chase_lo) → CH's previous location
    assert out.prev_vert.iloc[2] == "chase_lo"
    assert list(out.cls) == ["called", "whiff", "in_play"]
    assert out.ip_cls.iloc[2] == "single"
    assert out.bases.iloc[0] == "100"
    assert out.hb.iloc[0] == pytest.approx(6.0)  # RHP pfx_x -0.5 ft → 6 in of arm-side run


def test_sequencing_resets_each_plate_appearance():
    a = raw_pa([("FF", 5, "ball", None), ("FF", 5, "ball", None)], ab=1)
    b = raw_pa([("CU", 8, "called_strike", None)], ab=2)
    out = build(pd.concat([a, b]))
    assert out.prev_pt.iloc[2] == "none"


def test_spring_training_excluded():
    pa = raw_pa([("FF", 5, "ball", None)])
    pa["game_type"] = "S"
    assert build(pa).empty


def test_walk_forces_runners():
    assert walk("000") == ("100", 0)
    assert walk("010") == ("110", 0)
    assert walk("001") == ("101", 0)
    assert walk("101") == ("111", 0)
    assert walk("111") == ("111", 1)


def _toy_re():
    """RE that only depends on outs and runners on, plus a small count effect."""
    idx = pd.MultiIndex.from_product([COUNTS, BASES, [0, 1, 2]], names=["c", "bases", "outs"])
    vals = []
    for c, b, o in idx:
        balls, strikes = map(int, c.split("-"))
        vals.append((0.5 + 0.4 * b.count("1")) * (3 - o) / 3 + 0.03 * balls - 0.04 * strikes)
    re = pd.Series(vals, index=idx)
    ip_idx = pd.MultiIndex.from_product([IP_CLASSES, BASES, [0, 1, 2]], names=["ip", "bases", "outs"])
    ip = pd.Series([{"out": 0.1, "single": 0.8, "xbh": 1.2, "hr": 1.5 + b.count("1")}[e] for e, b, o in ip_idx], index=ip_idx)
    return re, ip


def test_outcome_values_follow_the_state_transitions():
    re, ip = _toy_re()
    v = outcome_values(re, ip).set_index(["outcome", "c", "bases", "outs"]).value
    # ball four with the bases loaded forces in a run
    assert v[("ball", "3-1", "111", 2)] == pytest.approx(1 + re[("0-0", "111", 2)] - re[("3-1", "111", 2)], abs=1e-4)
    # strike three with two outs ends the inning
    assert v[("called", "1-2", "010", 2)] == pytest.approx(-re[("1-2", "010", 2)], abs=1e-4)
    # strike three with one out adds an out and resets the count
    assert v[("whiff", "0-2", "000", 1)] == pytest.approx(re[("0-0", "000", 2)] - re[("0-2", "000", 1)], abs=1e-4)
    # a two-strike foul changes nothing; an early foul is a strike
    assert v[("foul", "2-2", "100", 0)] == 0
    assert v[("foul", "1-1", "100", 0)] == v[("called", "1-1", "100", 0)]
    # a grand slam is worth 4 runs minus the state's RE
    assert v[("hr", "0-0", "111", 0)] == pytest.approx(4.5 - re[("0-0", "111", 0)], abs=1e-4)
    # with two strikes a strike is always worse for the batter than a ball
    for c in ("0-2", "1-2", "2-2", "3-2"):
        assert v[("called", c, "000", 0)] < 0 < v[("ball", c, "000", 0)]


def test_expected_rv_combines_models():
    p_res = np.array([[0, 0, 0, 0, 0, 1.0]])
    p_con = np.array([[0.5, 0, 0, 0.5]])
    values = np.array([[0.04, -0.05, -0.1, -0.03, 0.3, -0.25, 0.45, 0.75, 1.4]])
    assert expected_rv(p_res, p_con, values)[0] == pytest.approx(0.5 * -0.25 + 0.5 * 1.4)
