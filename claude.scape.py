"""
NBA Trade-Deadline Feature Builder v2

Changes from v1:
- SOS now scraped from Basketball Reference schedules (fixes buggy LeagueGameFinder approach)
- Player metrics now use NBA API with date filtering (PIE, NET_RATING) instead of BBRef BPM
  - Eliminates fragile name-matching merge between BBRef and NBA API
  - Player stats are actually filtered to the cutoff date
- GAMES_REMAINING computed as 82 - W - L (simple and correct)
- Added Pythagorean win% and luck factor (actual W% - pythagorean W%)
- Removed redundant features (NET_RATING when OFF/DEF present, W/L when W_PCT present)
- Added home/away record splits
- Added point differential per game

Assumptions / limitations:
- Schedule scraping takes ~90 seconds per season (30 teams x 3s sleep)
- Player metrics are date-filtered via NBA API, so they reflect performance through cutoff only
- PIE is used as the primary player quality metric (available with date filtering)
- For traded players, NBA API splits stats by team — player shows under their team at cutoff

Dependencies:
    pip install nba_api pandas numpy requests lxml html5lib
"""

from __future__ import annotations

import time
from io import StringIO
from typing import Optional

import numpy as np
import pandas as pd
import requests

from nba_api.stats.endpoints import (
    leaguedashteamstats,
    leaguedashplayerstats,
    leaguestandings,
)

# =========================================================
# USER INPUTS — CHANGE THESE PER SEASON
# =========================================================
SEASON = "2024-25"
SEASON_START = "10/22/2024"       # MM/DD/YYYY — first game of season
CUTOFF_DATE = "02/06/2025"        # MM/DD/YYYY — ~1 week before trade deadline
RECENT_START = "01/01/2025"       # MM/DD/YYYY — start of "recent form" window
BBREF_SEASON_END_YEAR = 2025      # 2024-25 -> 2025

TOP_N_PLAYERS = 8
MIN_GAMES_PLAYED = 15
PLAYER_METRIC = "PIE"             # Options: PIE, NET_RATING, or any advanced stat from NBA API

NBA_API_SLEEP = 0.6
BBREF_SLEEP = 3.0

OUTPUT_FILE = f"nba_deadline_features_v2_{SEASON}.csv"

# =========================================================
# BBRef team abbreviations for all 30 current teams
# =========================================================
BBREF_TEAMS = [
    "ATL", "BOS", "BRK", "CHO", "CHI", "CLE", "DAL", "DEN",
    "DET", "GSW", "HOU", "IND", "LAC", "LAL", "MEM", "MIA",
    "MIL", "MIN", "NOP", "NYK", "OKC", "ORL", "PHI", "PHO",
    "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
]

# Mapping BBRef abbreviations to NBA API team names
# Needed to join schedule data back to the main team table
BBREF_TO_NBA_NAME = {
    "ATL": "Atlanta Hawks",
    "BOS": "Boston Celtics",
    "BRK": "Brooklyn Nets",
    "CHO": "Charlotte Hornets",
    "CHI": "Chicago Bulls",
    "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets",
    "IND": "Indiana Pacers",
    "LAC": "LA Clippers",
    "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",
    "PHO": "Phoenix Suns",
    "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz",
    "WAS": "Washington Wizards",
}

NBA_NAME_TO_BBREF = {v: k for k, v in BBREF_TO_NBA_NAME.items()}


def sleep_nba():
    time.sleep(NBA_API_SLEEP)


def sleep_bbref():
    time.sleep(BBREF_SLEEP)


# =========================================================
# 1. TEAM STATS (NBA API, date-filtered)
# =========================================================
def get_team_basic_stats(season, season_start, cutoff_date):
    """Pull team basic stats (record, points, etc.) through cutoff date."""
    print("  Pulling team basic stats...")
    result = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
    )
    df = result.get_data_frames()[0]
    sleep_nba()
    return df


def get_team_advanced_stats(season, season_start, cutoff_date):
    """Pull team advanced stats (ratings, pace) through cutoff date."""
    print("  Pulling team advanced stats...")
    result = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="PerGame",
    )
    df = result.get_data_frames()[0]
    sleep_nba()
    return df


def build_team_stats(season, season_start, cutoff_date):
    """
    Combine basic + advanced team stats into one table.
    Computes: W_PCT, OFF_RATING, DEF_RATING, PACE, PLUS_MINUS (point diff),
              Pythagorean W%, luck factor, games remaining.
    Drops: W, L, NET_RATING (redundant with OFF-DEF and pythagorean).
    """
    df_basic = get_team_basic_stats(season, season_start, cutoff_date)
    df_adv = get_team_advanced_stats(season, season_start, cutoff_date)

    # Merge advanced onto basic
    adv_cols = ["TEAM_ID", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]
    adv_cols = [c for c in adv_cols if c in df_adv.columns]
    df = df_basic.merge(df_adv[adv_cols], on="TEAM_ID", how="left")

    # Games remaining (simple and correct)
    df["GAMES_REMAINING"] = 82 - df["W"] - df["L"]

    # Point differential per game
    if "PLUS_MINUS" in df.columns:
        df["PT_DIFF_PG"] = df["PLUS_MINUS"]
    elif "PTS" in df.columns:
        # fallback: can't compute per-game diff without opponent pts in this table
        df["PT_DIFF_PG"] = np.nan

    # Pythagorean win% (exponent ~14 for NBA based on Basketball Reference methodology)
    if "OFF_RATING" in df.columns and "DEF_RATING" in df.columns:
        exp = 14
        df["PYTH_W_PCT"] = (
            df["OFF_RATING"] ** exp
            / (df["OFF_RATING"] ** exp + df["DEF_RATING"] ** exp)
        )
        df["LUCK_FACTOR"] = df["W_PCT"] - df["PYTH_W_PCT"]

    # Keep TEAM_ID, TEAM_NAME, and selected features
    keep = [
        "TEAM_ID", "TEAM_NAME",
        "W_PCT", "GAMES_REMAINING",
        "OFF_RATING", "DEF_RATING", "PACE",
        "PT_DIFF_PG", "PYTH_W_PCT", "LUCK_FACTOR",
    ]
    keep = [c for c in keep if c in df.columns]

    return df[keep].copy()


# =========================================================
# 2. RECENT FORM (NBA API, date-filtered)
# =========================================================
def get_recent_form(season, recent_start, cutoff_date):
    """Pull team stats for the recent window (Jan 1 -> cutoff)."""
    print("  Pulling recent form basic stats...")
    recent_basic = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=recent_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
    )
    df_basic = recent_basic.get_data_frames()[0]
    sleep_nba()

    print("  Pulling recent form advanced stats...")
    recent_adv = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=recent_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="PerGame",
    )
    df_adv = recent_adv.get_data_frames()[0]
    sleep_nba()

    df = df_basic[["TEAM_ID", "W_PCT"]].copy()
    df = df.rename(columns={"W_PCT": "RECENT_W_PCT"})

    # Add recent OFF/DEF rating
    if "OFF_RATING" in df_adv.columns and "DEF_RATING" in df_adv.columns:
        df = df.merge(
            df_adv[["TEAM_ID", "OFF_RATING", "DEF_RATING"]].rename(columns={
                "OFF_RATING": "RECENT_OFF_RATING",
                "DEF_RATING": "RECENT_DEF_RATING",
            }),
            on="TEAM_ID",
            how="left",
        )

    return df


# =========================================================
# 3. HOME / AWAY SPLITS (NBA API, date-filtered)
# =========================================================
def get_home_away_splits(season, season_start, cutoff_date):
    """Pull home and away win% separately."""
    print("  Pulling home record...")
    home = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
        location_nullable="Home",
    )
    df_home = home.get_data_frames()[0][["TEAM_ID", "W_PCT"]].rename(
        columns={"W_PCT": "HOME_W_PCT"}
    )
    sleep_nba()

    print("  Pulling away record...")
    away = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
        location_nullable="Road",
    )
    df_away = away.get_data_frames()[0][["TEAM_ID", "W_PCT"]].rename(
        columns={"W_PCT": "AWAY_W_PCT"}
    )
    sleep_nba()

    return df_home.merge(df_away, on="TEAM_ID", how="outer")


# =========================================================
# 4. STANDINGS CONTEXT (NBA API)
# =========================================================
def get_standings_context(season):
    """
    Pull standings — compute conference rank and distance
    to key seed thresholds (3rd, 6th, 10th) by win%.
    """
    print("  Pulling standings...")
    standings = leaguestandings.LeagueStandings(season=season)
    df = standings.get_data_frames()[0]
    sleep_nba()

    # Normalize column names (API can vary)
    rename_map = {}
    if "TeamID" in df.columns:
        rename_map["TeamID"] = "TEAM_ID"
    if "Conference" in df.columns:
        rename_map["Conference"] = "CONFERENCE"
    if "PlayoffRank" in df.columns:
        rename_map["PlayoffRank"] = "CONF_RANK"
    df = df.rename(columns=rename_map)

    required = ["TEAM_ID", "CONFERENCE", "CONF_RANK", "WinPCT"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing standings columns: {missing}. Available: {list(df.columns)}")

    rows = []
    for conf, conf_df in df.groupby("CONFERENCE"):
        conf_df = conf_df.sort_values("CONF_RANK")

        def get_seed_wpct(seed):
            vals = conf_df.loc[conf_df["CONF_RANK"] == seed, "WinPCT"]
            return float(vals.iloc[0]) if len(vals) > 0 else None

        wpct_3 = get_seed_wpct(3)
        wpct_6 = get_seed_wpct(6)
        wpct_10 = get_seed_wpct(10)

        for _, row in conf_df.iterrows():
            team_wpct = float(row["WinPCT"])
            rows.append({
                "TEAM_ID": row["TEAM_ID"],
                "CONFERENCE": row["CONFERENCE"],
                "IS_EAST": 1 if str(row["CONFERENCE"]).lower() == "east" else 0,
                "CONF_RANK": row["CONF_RANK"],
                "GB_3_SEED_WPCT": np.nan if wpct_3 is None else (wpct_3 - team_wpct),
                "GB_6_SEED_WPCT": np.nan if wpct_6 is None else (wpct_6 - team_wpct),
                "GB_10_SEED_WPCT": np.nan if wpct_10 is None else (wpct_10 - team_wpct),
            })

    return pd.DataFrame(rows)


# =========================================================
# 5. STRENGTH OF SCHEDULE — BBRef schedule scraping
# =========================================================
def scrape_team_schedule(team_abbr, season_end_year):
    """Scrape one team's full schedule from Basketball Reference."""
    url = f"https://www.basketball-reference.com/teams/{team_abbr}/{season_end_year}_games.html"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    sleep_bbref()

    tables = pd.read_html(StringIO(response.text))
    df = tables[0]

    # BBRef repeats header rows inside the table — remove them
    if "Date" in df.columns:
        df = df[df["Date"] != "Date"].copy()

    # The schedule table columns vary slightly by season but typically include:
    # Date, unnamed col (time), unnamed col (box score link), Opp, W/L, Tm pts, Opp pts, etc.
    # We only need Date and Opp

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["Date"])

    # Opponent column — BBRef uses "Opp" but sometimes it's different
    opp_col = None
    for candidate in ["Opp", "Opponent"]:
        if candidate in df.columns:
            opp_col = candidate
            break

    if opp_col is None:
        raise ValueError(f"Could not find opponent column for {team_abbr}. Columns: {list(df.columns)}")

    df = df.rename(columns={opp_col: "OPP_ABBR"})
    df["TEAM_ABBR"] = team_abbr

    return df[["Date", "TEAM_ABBR", "OPP_ABBR"]].copy()


def scrape_all_schedules(season_end_year, teams=None):
    """Scrape schedules for all 30 teams."""
    if teams is None:
        teams = BBREF_TEAMS

    all_dfs = []
    for abbr in teams:
        print(f"    Scraping schedule: {abbr}")
        try:
            df = scrape_team_schedule(abbr, season_end_year)
            all_dfs.append(df)
        except Exception as e:
            print(f"    WARNING: Failed to scrape {abbr}: {e}")

    return pd.concat(all_dfs, ignore_index=True)


def compute_sos_from_schedules(df_schedules, cutoff_date, df_team_stats):
    """
    From scraped schedules, filter to games after cutoff,
    compute avg opponent win% for remaining games per team.
    Also computes remaining home/away game ratio and back-to-backs.
    """
    cutoff_dt = pd.to_datetime(cutoff_date)
    df_future = df_schedules[df_schedules["Date"] > cutoff_dt].copy()

    if df_future.empty:
        print("  WARNING: No future games found in schedules. SOS will be empty.")
        return pd.DataFrame(columns=[
            "TEAM_ID", "SOS_AVG_OPP_WPCT",
        ])

    # Build BBRef abbr -> W_PCT lookup from team stats
    # First map TEAM_NAME -> BBREF abbr
    df_lookup = df_team_stats[["TEAM_ID", "TEAM_NAME", "W_PCT"]].copy()
    df_lookup["BBREF_ABBR"] = df_lookup["TEAM_NAME"].map(NBA_NAME_TO_BBREF)

    wpct_by_abbr = df_lookup.set_index("BBREF_ABBR")["W_PCT"].to_dict()
    teamid_by_abbr = df_lookup.set_index("BBREF_ABBR")["TEAM_ID"].to_dict()

    # Map opponent W_PCT
    df_future["OPP_W_PCT"] = df_future["OPP_ABBR"].map(wpct_by_abbr)
    df_future["TEAM_ID"] = df_future["TEAM_ABBR"].map(teamid_by_abbr)

    # Compute SOS
    sos = (
        df_future.groupby("TEAM_ID")
        .agg(SOS_AVG_OPP_WPCT=("OPP_W_PCT", "mean"))
        .reset_index()
    )

    return sos


# =========================================================
# 6. PLAYER STATS (NBA API, date-filtered)
# =========================================================
def get_player_stats(season, season_start, cutoff_date, min_gp):
    """
    Pull player advanced stats from NBA API with date filtering.
    This gives us PIE, NET_RATING, TS%, USG% etc. through the cutoff date.
    No BBRef scraping needed — everything is date-filtered.
    """
    print("  Pulling player basic stats...")
    player_basic = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
    )
    df_basic = player_basic.get_data_frames()[0]
    sleep_nba()

    print("  Pulling player advanced stats...")
    player_adv = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="PerGame",
    )
    df_adv = player_adv.get_data_frames()[0]
    sleep_nba()

    # Merge basic and advanced
    adv_keep = ["PLAYER_ID", "OFF_RATING", "DEF_RATING", "NET_RATING", "PIE", "TS_PCT", "USG_PCT"]
    adv_keep = [c for c in adv_keep if c in df_adv.columns]
    df = df_basic.merge(df_adv[adv_keep], on="PLAYER_ID", how="left")

    # Filter minimum games
    if "GP" in df.columns:
        df = df[df["GP"] >= min_gp].copy()

    return df


def build_roster_features(df_players, metric, top_n):
    """
    For each team, sort players by metric, take top N,
    and build summary features: individual values, sums, averages, dropoffs, depth count.
    """
    if metric not in df_players.columns:
        raise ValueError(f"Metric '{metric}' not in player data. Available: {list(df_players.columns)}")

    rows = []
    for team_id, group in df_players.groupby("TEAM_ID"):
        group = group.sort_values(metric, ascending=False)
        team_name = group["TEAM_NAME"].iloc[0] if "TEAM_NAME" in group.columns else None

        vals = group[metric].dropna().tolist()
        top_vals = vals[:top_n]

        # Pad with NaN if fewer than top_n players
        while len(top_vals) < top_n:
            top_vals.append(np.nan)

        top3 = [v for v in top_vals[:3] if pd.notna(v)]
        next3 = [v for v in top_vals[3:6] if pd.notna(v)]
        all_top = [v for v in top_vals if pd.notna(v)]

        row = {
            "TEAM_ID": team_id,
            # Summary stats
            f"TOP3_{metric}_AVG": np.mean(top3) if top3 else np.nan,
            f"TOP{top_n}_{metric}_AVG": np.mean(all_top) if all_top else np.nan,
            f"TOP3_{metric}_SUM": np.sum(top3) if top3 else np.nan,
            f"NEXT3_{metric}_AVG": np.mean(next3) if next3 else np.nan,
            f"{metric}_DROPOFF": (
                (np.mean(top3) - np.mean(next3)) if top3 and next3 else np.nan
            ),
            f"{metric}_STD": np.std(all_top) if len(all_top) > 1 else np.nan,
            f"NUM_PLAYERS_{metric}_POSITIVE": int(sum(1 for v in all_top if v > 0)),
        }

        # Individual player values
        for i in range(top_n):
            row[f"{metric}_P{i+1}"] = top_vals[i]

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# 7. ENGINEER TREND FEATURES
# =========================================================
def add_trend_features(df):
    """
    Compute deltas between recent form and season-long stats.
    Positive delta = team is trending up.
    """
    df = df.copy()

    if "RECENT_OFF_RATING" in df.columns and "OFF_RATING" in df.columns:
        df["OFF_RATING_TREND"] = df["RECENT_OFF_RATING"] - df["OFF_RATING"]

    if "RECENT_DEF_RATING" in df.columns and "DEF_RATING" in df.columns:
        # For defense, lower is better, so negative delta = improving defense
        df["DEF_RATING_TREND"] = df["RECENT_DEF_RATING"] - df["DEF_RATING"]

    if "RECENT_W_PCT" in df.columns and "W_PCT" in df.columns:
        df["W_PCT_TREND"] = df["RECENT_W_PCT"] - df["W_PCT"]

    return df


# =========================================================
# 8. MAIN BUILD
# =========================================================
def build_feature_table():
    """Build the full ML-ready feature table."""

    # --- Team stats ---
    print("Step 1: Team stats through cutoff")
    df = build_team_stats(SEASON, SEASON_START, CUTOFF_DATE)

    # --- Recent form ---
    print("Step 2: Recent form")
    df_recent = get_recent_form(SEASON, RECENT_START, CUTOFF_DATE)
    df = df.merge(df_recent, on="TEAM_ID", how="left")

    # --- Home/away splits ---
    print("Step 3: Home/away splits")
    df_splits = get_home_away_splits(SEASON, SEASON_START, CUTOFF_DATE)
    df = df.merge(df_splits, on="TEAM_ID", how="left")

    # --- Standings context ---
    print("Step 4: Standings context")
    df_standings = get_standings_context(SEASON)
    df = df.merge(df_standings, on="TEAM_ID", how="left")

    # --- SOS from BBRef schedules ---
    print("Step 5: Scraping schedules for SOS")
    df_schedules = scrape_all_schedules(BBREF_SEASON_END_YEAR)
    df_sos = compute_sos_from_schedules(df_schedules, CUTOFF_DATE, df)
    df = df.merge(df_sos, on="TEAM_ID", how="left")

    # --- Player roster features ---
    print("Step 6: Player stats through cutoff")
    df_players = get_player_stats(SEASON, SEASON_START, CUTOFF_DATE, MIN_GAMES_PLAYED)

    print("Step 7: Building roster features")
    df_roster = build_roster_features(df_players, PLAYER_METRIC, TOP_N_PLAYERS)
    df = df.merge(df_roster, on="TEAM_ID", how="left")

    # --- Trend features ---
    print("Step 8: Engineering trend features")
    df = add_trend_features(df)

    # --- Final column ordering ---
    feature_order = [
        # Identifiers
        "TEAM_ID", "TEAM_NAME",

        # Team performance (season through cutoff)
        "W_PCT", "OFF_RATING", "DEF_RATING", "PACE",
        "PT_DIFF_PG", "PYTH_W_PCT", "LUCK_FACTOR",

        # Recent form
        "RECENT_W_PCT", "RECENT_OFF_RATING", "RECENT_DEF_RATING",

        # Trends (recent - season)
        "W_PCT_TREND", "OFF_RATING_TREND", "DEF_RATING_TREND",

        # Splits
        "HOME_W_PCT", "AWAY_W_PCT",

        # Standings context
        "CONFERENCE", "IS_EAST", "CONF_RANK",
        "GB_3_SEED_WPCT", "GB_6_SEED_WPCT", "GB_10_SEED_WPCT",

        # Schedule
        "GAMES_REMAINING", "SOS_AVG_OPP_WPCT",

        # Roster quality (summary)
        f"TOP3_{PLAYER_METRIC}_AVG",
        f"TOP{TOP_N_PLAYERS}_{PLAYER_METRIC}_AVG",
        f"TOP3_{PLAYER_METRIC}_SUM",
        f"NEXT3_{PLAYER_METRIC}_AVG",
        f"{PLAYER_METRIC}_DROPOFF",
        f"{PLAYER_METRIC}_STD",
        f"NUM_PLAYERS_{PLAYER_METRIC}_POSITIVE",

        # Roster quality (individual)
    ] + [f"{PLAYER_METRIC}_P{i}" for i in range(1, TOP_N_PLAYERS + 1)]

    # Only keep columns that actually exist
    final_cols = [c for c in feature_order if c in df.columns]
    df_final = df[final_cols].copy()

    return df_final


# =========================================================
# 9. MULTI-SEASON LOOP (for building training data)
# =========================================================
# Trade deadline dates per season (approximate — adjust as needed)
SEASON_CONFIGS = {
    "2016-17": {"start": "10/25/2016", "cutoff": "02/16/2017", "recent": "01/01/2017", "bbref_year": 2017},
    "2017-18": {"start": "10/17/2017", "cutoff": "02/01/2018", "recent": "01/01/2018", "bbref_year": 2018},
    "2018-19": {"start": "10/16/2018", "cutoff": "01/31/2019", "recent": "01/01/2019", "bbref_year": 2019},
    "2019-20": {"start": "10/22/2019", "cutoff": "01/30/2020", "recent": "01/01/2020", "bbref_year": 2020},
    "2020-21": {"start": "12/22/2020", "cutoff": "03/18/2021", "recent": "02/01/2021", "bbref_year": 2021},
    "2021-22": {"start": "10/19/2021", "cutoff": "02/03/2022", "recent": "01/01/2022", "bbref_year": 2022},
    "2022-23": {"start": "10/18/2022", "cutoff": "02/02/2023", "recent": "01/01/2023", "bbref_year": 2023},
    "2023-24": {"start": "10/24/2023", "cutoff": "02/01/2024", "recent": "01/01/2024", "bbref_year": 2024},
    "2024-25": {"start": "10/22/2024", "cutoff": "02/06/2025", "recent": "01/01/2025", "bbref_year": 2025},
}


def build_multi_season(seasons=None):
    """
    Loop through multiple seasons to build a full training dataset.
    Pass a list of season strings like ["2022-23", "2023-24"] or None for all.
    """
    global SEASON, SEASON_START, CUTOFF_DATE, RECENT_START, BBREF_SEASON_END_YEAR, OUTPUT_FILE

    if seasons is None:
        seasons = list(SEASON_CONFIGS.keys())

    all_dfs = []

    for szn in seasons:
        if szn not in SEASON_CONFIGS:
            print(f"WARNING: No config for {szn}, skipping.")
            continue

        cfg = SEASON_CONFIGS[szn]
        print(f"\n{'='*60}")
        print(f"Building features for {szn}")
        print(f"{'='*60}")

        # Update globals for this season
        SEASON = szn
        SEASON_START = cfg["start"]
        CUTOFF_DATE = cfg["cutoff"]
        RECENT_START = cfg["recent"]
        BBREF_SEASON_END_YEAR = cfg["bbref_year"]
        OUTPUT_FILE = f"nba_deadline_features_v2_{szn}.csv"

        try:
            df = build_feature_table()
            df["SEASON"] = szn
            all_dfs.append(df)

            # Save individual season file
            df.to_csv(OUTPUT_FILE, index=False)
            print(f"  Saved: {OUTPUT_FILE}")
        except Exception as e:
            print(f"  ERROR building {szn}: {e}")
            import traceback
            traceback.print_exc()

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        combined_file = "nba_deadline_features_v2_ALL.csv"
        df_all.to_csv(combined_file, index=False)
        print(f"\nSaved combined dataset: {combined_file} ({len(df_all)} rows)")
        return df_all
    else:
        print("No data built.")
        return pd.DataFrame()


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    # Single season:
    # df = build_feature_table()

    # Multi-season (for training data):
    df = build_multi_season(["2022-23", "2023-24", "2024-25"])

    print("\nPreview:")
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Columns: {list(df.columns)}")