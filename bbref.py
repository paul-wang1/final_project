"""
NBA Trade Deadline ML Model - Data Collection Script
=====================================================
Collects team and player features snapshotted at the trade deadline,
with end-of-season seed as the label (Tier 1-4).

Data Sources:
- nba_api: team stats, game logs, standings (pip install nba_api)
- Basketball Reference: player advanced stats via web scraping

Tiers (based on final conference seed):
- Tier 1 (Contender):    Seeds 1-3
- Tier 2 (Playoff):      Seeds 4-6
- Tier 3 (No Man's Land): Seeds 7-12
- Tier 4 (Tank):          Seeds 13-15

Usage:
    pip install nba_api pandas numpy lxml requests
    python nba_deadline_data.py

Output:
    nba_deadline_dataset.csv — one row per team per season

Runtime:
    ~15-20 minutes (API rate limiting, BBRef scraping delays)
"""

import pandas as pd
import numpy as np
import time
import warnings
import requests
from io import StringIO

from nba_api.stats.endpoints import (
    LeagueDashTeamStats,
    TeamGameLogs,
    LeagueStandings,
)
from nba_api.stats.static import teams as nba_teams

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

# Trade deadline dates for each season
TRADE_DEADLINES = {
    "2014-15": "2015-02-19",
    "2015-16": "2016-02-18",
    "2016-17": "2017-02-23",
    "2017-18": "2018-02-08",
    "2018-19": "2019-02-07",
    "2019-20": "2020-02-06",
    # "2020-21": "2021-03-25",  # COVID — uncomment if you want it
    "2021-22": "2022-02-10",
    "2022-23": "2023-02-09",
    "2023-24": "2024-02-08",
    "2024-25": "2025-02-06",
}

SEASONS = list(TRADE_DEADLINES.keys())

# Delays to avoid rate limiting
NBA_API_DELAY = 1.5   # seconds between nba_api calls
BBREF_DELAY = 4.0     # BBRef rate limits aggressively

# BBRef uses slightly different team abbreviations
BBREF_TO_NBA = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX", "NOH": "NOP"}
NBA_TO_BBREF = {v: k for k, v in BBREF_TO_NBA.items()}


# ============================================================
# HELPERS
# ============================================================

def get_team_id_map() -> dict:
    """nba_api TEAM_ID -> abbreviation."""
    return {t["id"]: t["abbreviation"] for t in nba_teams.get_teams()}


def assign_tier(seed: int) -> int:
    """Final conference seed -> tier label."""
    if seed <= 3:   return 1  # Contender
    if seed <= 6:   return 2  # Playoff
    if seed <= 12:  return 3  # No man's land
    return 4                  # Tank


# ============================================================
# 1. TEAM STATS AT DEADLINE (nba_api)
# ============================================================

def get_team_advanced_stats(season: str, deadline: str) -> pd.DataFrame:
    """OffRtg, DefRtg, NetRtg, Pace — games through the deadline."""
    print(f"  [nba_api] Team advanced stats through {deadline}...")
    try:
        data = LeagueDashTeamStats(
            season=season,
            measure_type_detailed_defense="Advanced",
            date_to_nullable=deadline,
            season_type_all_star="Regular Season",
        )
        time.sleep(NBA_API_DELAY)
        df = data.get_data_frames()[0]
        keep = ["TEAM_ID", "TEAM_NAME", "W", "L", "W_PCT",
                "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]
        return df[[c for c in keep if c in df.columns]].copy()
    except Exception as e:
        print(f"    ERROR: {e}")
        return pd.DataFrame()


def get_momentum(season: str, deadline: str, n: int = 15) -> pd.DataFrame:
    """Win%, avg +/- over last N games before deadline."""
    print(f"  [nba_api] Last-{n} game momentum...")
    try:
        logs = TeamGameLogs(
            season_nullable=season,
            season_type_nullable="Regular Season",
            date_to_nullable=deadline,
        )
        time.sleep(NBA_API_DELAY)
        df = logs.get_data_frames()[0]
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        df = df.sort_values(["TEAM_ID", "GAME_DATE"], ascending=[True, False])

        last_n = df.groupby("TEAM_ID").head(n)
        out = last_n.groupby("TEAM_ID").agg(
            wins_last=("WL", lambda x: (x == "W").sum()),
            games_last=("WL", "count"),
            pm_last=("PLUS_MINUS", "mean"),
        ).reset_index()
        out["wpct_last"] = out["wins_last"] / out["games_last"]
        return out
    except Exception as e:
        print(f"    ERROR: {e}")
        return pd.DataFrame()


def get_final_standings(season: str) -> pd.DataFrame:
    """End-of-season standings — provides the label."""
    print(f"  [nba_api] Final standings...")
    try:
        data = LeagueStandings(season=season, season_type="Regular Season")
        time.sleep(NBA_API_DELAY)
        df = data.get_data_frames()[0]
        keep = ["TeamID", "TeamName", "Conference", "PlayoffRank", "Record", "WinPCT"]
        df = df[[c for c in keep if c in df.columns]].copy()
        df.rename(columns={"TeamID": "TEAM_ID", "PlayoffRank": "FINAL_SEED"}, inplace=True)
        return df
    except Exception as e:
        print(f"    ERROR: {e}")
        return pd.DataFrame()


def get_deadline_context(season: str, deadline: str, final: pd.DataFrame) -> pd.DataFrame:
    """Conference rank, games behind 3rd/6th/10th seed at deadline."""
    print(f"  [nba_api] Deadline standings context...")
    try:
        logs = TeamGameLogs(
            season_nullable=season,
            season_type_nullable="Regular Season",
            date_to_nullable=deadline,
        )
        time.sleep(NBA_API_DELAY)
        df = logs.get_data_frames()[0]

        rec = df.groupby("TEAM_ID").agg(
            w=("WL", lambda x: (x == "W").sum()),
            l=("WL", lambda x: (x == "L").sum()),
        ).reset_index()
        rec["wpct_dl"] = rec["w"] / (rec["w"] + rec["l"])
        rec["gp_dl"] = rec["w"] + rec["l"]
        rec = rec.merge(final[["TEAM_ID", "Conference"]], on="TEAM_ID", how="left")

        # Conference rank
        for c in ["East", "West"]:
            m = rec["Conference"] == c
            rec.loc[m, "crank_dl"] = rec.loc[m, "wpct_dl"].rank(
                ascending=False, method="min"
            ).astype(int)

        # Games behind Nth seed
        def gb(grp, n):
            s = grp.sort_values("wpct_dl", ascending=False)
            if len(s) < n:
                return pd.Series(np.nan, index=grp.index)
            ref = s.iloc[n - 1]
            return ((ref["w"] - grp["w"]) - (ref["l"] - grp["l"])) / 2

        for c in ["East", "West"]:
            m = rec["Conference"] == c
            cg = rec.loc[m]
            rec.loc[m, "gb3"] = gb(cg, 3)
            rec.loc[m, "gb6"] = gb(cg, 6)
            rec.loc[m, "gb10"] = gb(cg, 10)

        return rec
    except Exception as e:
        print(f"    ERROR: {e}")
        return pd.DataFrame()


# ============================================================
# 2. PLAYER ADVANCED STATS (Basketball Reference)
# ============================================================

def scrape_bbref_advanced(season_end_year: int) -> pd.DataFrame:
    """
    Scrape BBRef advanced stats table (BPM, VORP, PER, WS/48, etc).
    Uses lxml HTML parser directly (same approach as the working bench scraper).
    """
    url = f"https://www.basketball-reference.com/leagues/NBA_{season_end_year}_advanced.html"
    print(f"  [BBRef] {url}")

    try:
        result = requests.get(url)

        if result.status_code == 429:
            print("    Rate limited! Waiting 60s...")
            time.sleep(60)
            result = requests.get(url)
        elif result.status_code == 403:
            print("    Forbidden! Waiting 120s...")
            time.sleep(120)
            result = requests.get(url)

        result.raise_for_status()

        # Use pd.read_html to find the advanced stats table
        # BBRef pages have multiple tables; the one with BPM is what we want
        tables = pd.read_html(StringIO(result.text))
        print(f"    Found {len(tables)} tables on page")

        df = None
        for i, t in enumerate(tables):
            if "BPM" in t.columns:
                print(f"    Using table #{i} (has BPM column, shape {t.shape})")
                df = t
                break

        if df is None:
            print(f"    No table with BPM column found for {season_end_year}")
            return pd.DataFrame()

        time.sleep(BBREF_DELAY)
        return _clean_bbref_df(df)

    except Exception as e:
        print(f"    ERROR: {e}")
        return pd.DataFrame()


def _clean_bbref_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw BBRef advanced stats DataFrame."""
    df = df[df["Player"] != "Player"].copy()

    # Keep TOT row for traded players, drop per-team duplicates
    tot = df[df["Tm"] == "TOT"]["Player"].unique()
    df = df[(df["Tm"] == "TOT") | (~df["Player"].isin(tot))].copy()

    for col in ["G", "MP", "PER", "TS%", "USG%", "OWS", "DWS",
                 "WS", "WS/48", "OBPM", "DBPM", "BPM", "VORP"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def roster_features(players: pd.DataFrame, abbr: str) -> dict:
    """BPM-based roster quality features for one team."""
    opts = [abbr, NBA_TO_BBREF.get(abbr, abbr)]
    tp = players[players["Tm"].isin(opts)].copy()
    if tp.empty:
        return {}

    tp = tp[tp["MP"] >= 200].sort_values("BPM", ascending=False)
    bpm = tp["BPM"].tolist()
    while len(bpm) < 8:
        bpm.append(-2.0)

    return {
        "player1_bpm": bpm[0],
        "player2_bpm": bpm[1],
        "player3_bpm": bpm[2],
        "top3_bpm_sum": sum(bpm[:3]),
        "top6_bpm_sum": sum(bpm[:6]),
        "top8_bpm_sum": sum(bpm[:8]),
        "bpm_dropoff": np.mean(bpm[:3]) - np.mean(bpm[3:6]),
        "n_positive_bpm": sum(1 for b in bpm[:8] if b > 0),
        "best_bpm": bpm[0],
    }


# ============================================================
# 3. ASSEMBLE ONE SEASON
# ============================================================

def process_season(season: str) -> list[dict]:
    deadline = TRADE_DEADLINES[season]
    end_yr = int("20" + season.split("-")[1])
    tm = get_team_id_map()

    print(f"\n{'='*60}")
    print(f"  {season}  |  deadline {deadline}")
    print(f"{'='*60}")

    ts   = get_team_advanced_stats(season, deadline)
    mom  = get_momentum(season, deadline, 15)
    fin  = get_final_standings(season)
    if fin.empty:
        return []
    ctx  = get_deadline_context(season, deadline, fin)
    plyr = scrape_bbref_advanced(end_yr)

    rows = []
    for tid in fin["TEAM_ID"].unique():
        a = tm.get(tid, "UNK")
        r = {"season": season, "team_id": tid, "team_abbr": a}

        # --- team stats ---
        if not ts.empty:
            t = ts[ts["TEAM_ID"] == tid]
            if not t.empty:
                t = t.iloc[0]
                r["team_name"]  = t.get("TEAM_NAME", "")
                r["win_pct"]    = t.get("W_PCT")
                r["off_rating"] = t.get("OFF_RATING")
                r["def_rating"] = t.get("DEF_RATING")
                r["net_rating"] = t.get("NET_RATING")
                r["pace"]       = t.get("PACE")

        # --- momentum ---
        if not mom.empty:
            m = mom[mom["TEAM_ID"] == tid]
            if not m.empty:
                m = m.iloc[0]
                r["win_pct_last_15"]    = m.get("wpct_last")
                r["plus_minus_last_15"] = m.get("pm_last")
                if pd.notna(r.get("net_rating")):
                    r["net_rating_delta"] = m.get("pm_last", 0) - r["net_rating"]

        # --- deadline standings context ---
        if not ctx.empty:
            d = ctx[ctx["TEAM_ID"] == tid]
            if not d.empty:
                d = d.iloc[0]
                r["conference"]            = d.get("Conference", "")
                r["conference_east"]       = 1 if d.get("Conference") == "East" else 0
                r["conf_rank_at_deadline"] = d.get("crank_dl")
                r["gp_at_deadline"]        = d.get("gp_dl")
                r["gb_3rd_seed"]           = d.get("gb3")
                r["gb_6th_seed"]           = d.get("gb6")
                r["gb_10th_seed"]          = d.get("gb10")

        # --- roster quality ---
        if not plyr.empty:
            r.update(roster_features(plyr, a))

        # --- label ---
        f = fin[fin["TEAM_ID"] == tid]
        if not f.empty:
            seed = f.iloc[0].get("FINAL_SEED")
            if pd.notna(seed):
                r["final_seed"] = int(seed)
                r["tier"]       = assign_tier(int(seed))

        rows.append(r)
    return rows


# ============================================================
# 4. MAIN
# ============================================================

def main():
    print("NBA Trade Deadline ML — Data Collection")
    print(f"Seasons: {SEASONS}")
    print(f"Expected: ~{len(SEASONS) * 30} rows\n")

    all_rows = []
    for season in SEASONS:
        rows = process_season(season)
        all_rows.extend(rows)
        print(f"  -> {len(rows)} rows for {season}")

    df = pd.DataFrame(all_rows)

    # Nice column order
    order = [
        "season", "team_id", "team_abbr", "team_name", "conference",
        "win_pct", "off_rating", "def_rating", "net_rating", "pace",
        "win_pct_last_15", "plus_minus_last_15", "net_rating_delta",
        "conference_east", "conf_rank_at_deadline", "gp_at_deadline",
        "gb_3rd_seed", "gb_6th_seed", "gb_10th_seed",
        "player1_bpm", "player2_bpm", "player3_bpm",
        "top3_bpm_sum", "top6_bpm_sum", "top8_bpm_sum",
        "bpm_dropoff", "n_positive_bpm", "best_bpm",
        "final_seed", "tier",
    ]
    order = [c for c in order if c in df.columns]
    df = df[order]

    df.to_csv("nba_deadline_dataset.csv", index=False)

    print(f"\n{'='*60}")
    print(f"SAVED: {len(df)} rows -> nba_deadline_dataset.csv")
    print(f"Shape: {df.shape}")
    if "tier" in df.columns:
        print(f"\nTier distribution:\n{df['tier'].value_counts().sort_index().to_string()}")
    print(f"\nColumns:\n  {chr(10).join(df.columns)}")
    if len(df) > 0:
        print(f"\nSample row (first):")
        for k, v in df.iloc[0].items():
            print(f"  {k:.<30} {v}")


if __name__ == "__main__":
    main()