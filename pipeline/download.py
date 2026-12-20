"""Download pitch-level Statcast data (Baseball Savant, via pybaseball) and the Chadwick
player register (maps MLBAM ids in Statcast to player names).

Saved month by month (data/raw/statcast/YYYY-MM.parquet) so an interrupted run resumes
where it stopped. A full season takes roughly 30-60 minutes.

    python pipeline/download.py              # default seasons
    python pipeline/download.py 2023 2024    # specific seasons
"""
from pathlib import Path
import sys
import warnings

import pandas as pd
from pybaseball import cache, chadwick_register, statcast

warnings.filterwarnings("ignore")
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
DEFAULT_SEASONS = [2024, 2025, 2026]
MONTHS = range(3, 12)  # March (spring/openers) through November (postseason)


def main(seasons):
    cache.disable()
    (RAW / "statcast").mkdir(parents=True, exist_ok=True)
    reg = RAW / "chadwick_register.parquet"
    if not reg.exists():
        print("  chadwick register", flush=True)
        chadwick_register().to_parquet(reg)

    for year in seasons:
        for m in MONTHS:
            dest = RAW / "statcast" / f"{year}-{m:02d}.parquet"
            if dest.exists():
                continue
            start = pd.Timestamp(year, m, 1)
            end = start + pd.offsets.MonthEnd(0)
            print(f"  statcast {start.date()} → {end.date()}", flush=True)
            df = statcast(str(start.date()), str(end.date()), verbose=False, parallel=True)
            if df is None or df.empty:
                df = pd.DataFrame()
            df.to_parquet(dest)  # an empty file marks "nothing that month" so it isn't refetched
            print(f"    {len(df):,} pitches", flush=True)
    print("done")


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(args or DEFAULT_SEASONS)
