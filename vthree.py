"""
NBA Trade-Deadline Feature Builder v4

Changes from v3:
- SOS FIX: BBRef schedule scraper now uses "Opponent" column (full team names)
  instead of "Opp" column (which was actually opponent points scored)
- SOS mapping uses full team names directly, no abbreviation translation needed
- All references to OPP_ABBR replaced with OPP_NAME

Dependencies:
    pip install nba_api pandas numpy requests lxml html5lib
"""

from __future__ import annotations

import time
from io import StringIO

import numpy as np
import pandas as pd
import requests

from nba_api.stats.endpoints import (
    leaguedashteamstats,
    leaguedashplayerstats,
)

# =========================================================
# USER INPUTS
# =========================================================
SEASON = "2024-25"
SEASON_START = "10/22/2024"
CUTOFF_DATE = "02/06/2025"
RECENT_START = "01/01/2025"
BBREF_SEASON_END_YEAR = 2025

TOP_N_PLAYERS = 8
MIN_GAMES_PLAYED = 15
PLAYER_METRIC = "PIE"

NBA_API_SLEEP = 1.5
BBREF_SLEEP = 4.0
POST_BBREF_WAIT = 30
MAX_RETRIES = 3
RETRY_WAIT = 30

OUTPUT_FILE = f"nba_deadline_features_v4_{SEASON}.csv"

# =========================================================
# BBRef team abbreviations for all 30 current teams
# =========================================================
BBREF_TEAMS = [
    "ATL", "BOS", "BRK", "CHO", "CHI", "CLE", "DAL", "DEN",
    "DET", "GSW", "HOU", "IND", "LAC", "LAL", "MEM", "MIA",
    "MIL", "MIN", "NOP", "NYK", "OKC", "ORL", "PHI", "PHO",
    "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
]

# Mapping BBRef abbreviation -> NBA API TEAM_NAME
# Used to map TEAM_ABBR (our team) to TEAM_ID
BBREF_TO_NBA_NAME = {
    "ATL": "Atlanta Hawks",
    "BOS": "Boston Celtics",
    "BRK": "Brooklyn Nets",
    "BKN": "Brooklyn Nets",
    "CHO": "Charlotte Hornets",
    "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls",
    "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors",
    "GS":  "Golden State Warriors",
    "HOU": "Houston Rockets",
    "IND": "Indiana Pacers",
    "LAC": "LA Clippers",
    "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans",
    "NOH": "New Orleans Hornets",
    "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",
    "PHO": "Phoenix Suns",
    "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz",
    "WAS": "Washington Wizards",
}

NBA_NAME_TO_BBREF = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BRK",
    "Charlotte Hornets": "CHO",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHO",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}

# BBRef uses slightly different team names in some cases
# This maps BBRef schedule opponent names -> NBA API TEAM_NAME
BBREF_OPP_NAME_FIXES = {
    "Los Angeles Clippers": "LA Clippers",
    "LA Lakers": "Los Angeles Lakers",
}

# Conference membership (hasn't changed since 2004)
EAST_TEAMS = [
    "Atlanta Hawks", "Boston Celtics", "Brooklyn Nets",
    "Charlotte Hornets", "Chicago Bulls", "Cleveland Cavaliers",
    "Detroit Pistons", "Indiana Pacers", "Miami Heat",
    "Milwaukee Bucks", "New York Knicks", "Orlando Magic",
    "Philadelphia 76ers", "Toronto Raptors", "Washington Wizards",
]

WEST_TEAMS = [
    "Dallas Mavericks", "Denver Nuggets", "Golden State Warriors",
    "Houston Rockets", "LA Clippers", "Los Angeles Lakers",
    "Memphis Grizzlies", "Minnesota Timberwolves", "New Orleans Pelicans",
    "Oklahoma City Thunder", "Phoenix Suns", "Portland Trail Blazers",
    "Sacramento Kings", "San Antonio Spurs", "Utah Jazz",
]


def sleep_nba():
    time.sleep(NBA_API_SLEEP)


def sleep_bbref():
    time.sleep(BBREF_SLEEP)


# =========================================================
# RETRY LOGIC
# =========================================================
def call_with_retry(func, label="API call", max_retries=MAX_RETRIES, wait=RETRY_WAIT):
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            if attempt < max_retries - 1:
                backoff = wait * (attempt + 1)
                print(f"  Retry {attempt + 1}/{max_retries} for {label}: {e}")
                print(f"  Waiting {backoff}s...")
                time.sleep(backoff)
            else:
                print(f"  FAILED {label} after {max_retries} attempts.")
                raise


# =========================================================
# 1. TEAM STATS (NBA API, date-filtered)
# =========================================================
def get_team_basic_stats(season, season_start, cutoff_date):
    print("  Pulling team basic stats...")
    result = call_with_retry(
        lambda: leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            date_from_nullable=season_start,
            date_to_nullable=cutoff_date,
            measure_type_detailed_defense="Base",
            per_mode_detailed="PerGame",
        ),
        label="team basic stats",
    )
    df = result.get_data_frames()[0]
    sleep_nba()
    return df


def get_team_advanced_stats(season, season_start, cutoff_date):
    print("  Pulling team advanced stats...")
    result = call_with_retry(
        lambda: leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            date_from_nullable=season_start,
            date_to_nullable=cutoff_date,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
        ),
        label="team advanced stats",
    )
    df = result.get_data_frames()[0]
    sleep_nba()
    return df


def build_team_stats(season, season_start, cutoff_date):
    df_basic = get_team_basic_stats(season, season_start, cutoff_date)
    df_adv = get_team_advanced_stats(season, season_start, cutoff_date)

    adv_cols = ["TEAM_ID", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]
    adv_cols = [c for c in adv_cols if c in df_adv.columns]
    df = df_basic.merge(df_adv[adv_cols], on="TEAM_ID", how="left")

    df["GAMES_REMAINING"] = 82 - df["W"] - df["L"]

    if "PLUS_MINUS" in df.columns:
        df["PT_DIFF_PG"] = df["PLUS_MINUS"]
    else:
        df["PT_DIFF_PG"] = np.nan

    if "OFF_RATING" in df.columns and "DEF_RATING" in df.columns:
        exp = 14
        df["PYTH_W_PCT"] = (
            df["OFF_RATING"] ** exp
            / (df["OFF_RATING"] ** exp + df["DEF_RATING"] ** exp)
        )
        df["LUCK_FACTOR"] = df["W_PCT"] - df["PYTH_W_PCT"]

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
    print("  Pulling recent form basic stats...")
    recent_basic = call_with_retry(
        lambda: leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            date_from_nullable=recent_start,
            date_to_nullable=cutoff_date,
            measure_type_detailed_defense="Base",
            per_mode_detailed="PerGame",
        ),
        label="recent form basic",
    )
    df_basic = recent_basic.get_data_frames()[0]
    sleep_nba()

    print("  Pulling recent form advanced stats...")
    recent_adv = call_with_retry(
        lambda: leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            date_from_nullable=recent_start,
            date_to_nullable=cutoff_date,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
        ),
        label="recent form advanced",
    )
    df_adv = recent_adv.get_data_frames()[0]
    sleep_nba()

    df = df_basic[["TEAM_ID", "W_PCT"]].copy()
    df = df.rename(columns={"W_PCT": "RECENT_W_PCT"})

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
    print("  Pulling home record...")
    home = call_with_retry(
        lambda: leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            date_from_nullable=season_start,
            date_to_nullable=cutoff_date,
            measure_type_detailed_defense="Base",
            per_mode_detailed="PerGame",
            location_nullable="Home",
        ),
        label="home splits",
    )
    df_home = home.get_data_frames()[0][["TEAM_ID", "W_PCT"]].rename(
        columns={"W_PCT": "HOME_W_PCT"}
    )
    sleep_nba()

    print("  Pulling away record...")
    away = call_with_retry(
        lambda: leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            date_from_nullable=season_start,
            date_to_nullable=cutoff_date,
            measure_type_detailed_defense="Base",
            per_mode_detailed="PerGame",
            location_nullable="Road",
        ),
        label="away splits",
    )
    df_away = away.get_data_frames()[0][["TEAM_ID", "W_PCT"]].rename(
        columns={"W_PCT": "AWAY_W_PCT"}
    )
    sleep_nba()

    return df_home.merge(df_away, on="TEAM_ID", how="outer")


# =========================================================
# 4. STANDINGS — COMPUTED FROM DATE-FILTERED W_PCT
# =========================================================
def compute_standings(df_teams):
    df = df_teams[["TEAM_ID", "TEAM_NAME", "W_PCT"]].copy()

    df["CONFERENCE"] = df["TEAM_NAME"].apply(
        lambda x: "East" if x in EAST_TEAMS else ("West" if x in WEST_TEAMS else "Unknown")
    )
    df["IS_EAST"] = (df["CONFERENCE"] == "East").astype(int)

    df["CONF_RANK"] = (
        df.groupby("CONFERENCE")["W_PCT"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    rows = []
    for conf in ["East", "West"]:
        conf_df = df[df["CONFERENCE"] == conf].sort_values("CONF_RANK")

        def get_seed_wpct(seed):
            vals = conf_df.loc[conf_df["CONF_RANK"] == seed, "W_PCT"]
            return float(vals.iloc[0]) if len(vals) > 0 else None

        wpct_3 = get_seed_wpct(3)
        wpct_6 = get_seed_wpct(6)
        wpct_10 = get_seed_wpct(10)

        for _, row in conf_df.iterrows():
            team_wpct = float(row["W_PCT"])
            rows.append({
                "TEAM_ID": row["TEAM_ID"],
                "CONFERENCE": conf,
                "IS_EAST": row["IS_EAST"],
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
    """
    Scrape one team's full schedule from Basketball Reference.
    Uses the "Opponent" column which contains full team names.
    """
    url = f"https://www.basketball-reference.com/teams/{team_abbr}/{season_end_year}_games.html"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    sleep_bbref()

    tables = pd.read_html(StringIO(response.text))
    df = tables[0]

    # Remove repeated header rows
    if "Date" in df.columns:
        df = df[df["Date"] != "Date"].copy()

    df["Date"] = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
    df = df.dropna(subset=["Date"])

    # Use the "Opponent" column (full team names), NOT "Opp" (which is points)
    if "Opponent" not in df.columns:
        raise ValueError(f"No 'Opponent' column for {team_abbr}. Columns: {list(df.columns)}")

    df["TEAM_ABBR"] = team_abbr
    df["OPP_NAME"] = df["Opponent"].astype(str).str.strip()

    # Apply name fixes for BBRef quirks (e.g. "Los Angeles Clippers" -> "LA Clippers")
    df["OPP_NAME"] = df["OPP_NAME"].replace(BBREF_OPP_NAME_FIXES)

    return df[["Date", "TEAM_ABBR", "OPP_NAME"]].copy()


def scrape_all_schedules(season_end_year, teams=None):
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

    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)

    # Debug: print unique opponent names
    unique_opps = sorted(combined["OPP_NAME"].unique())
    print(f"\n  Unique opponent names found in schedules ({len(unique_opps)} teams):")
    for opp in unique_opps:
        print(f"    {opp}")

    return combined


def compute_sos_from_schedules(df_schedules, cutoff_date, df_team_stats):
    """
    From scraped schedules, filter to games after cutoff,
    compute avg opponent win% for remaining games.
    Maps using full team names directly (no abbreviation needed for opponents).
    """
    if df_schedules.empty:
        print("  WARNING: No schedule data. SOS will be empty.")
        return pd.DataFrame(columns=["TEAM_ID", "SOS_AVG_OPP_WPCT"])

    cutoff_dt = pd.to_datetime(cutoff_date)
    df_future = df_schedules[df_schedules["Date"] > cutoff_dt].copy()

    if df_future.empty:
        print("  WARNING: No future games found after cutoff. SOS will be empty.")
        return pd.DataFrame(columns=["TEAM_ID", "SOS_AVG_OPP_WPCT"])

    # Opponent name -> W_PCT (direct match, no abbreviation needed)
    wpct_by_name = df_team_stats.set_index("TEAM_NAME")["W_PCT"].to_dict()

    # Team abbreviation -> TEAM_ID (for the team column)
    teamid_by_abbr = {}
    for abbr, name in BBREF_TO_NBA_NAME.items():
        matches = df_team_stats.loc[df_team_stats["TEAM_NAME"] == name, "TEAM_ID"]
        if len(matches) > 0:
            teamid_by_abbr[abbr] = matches.iloc[0]

    df_future["OPP_W_PCT"] = df_future["OPP_NAME"].map(wpct_by_name)
    df_future["TEAM_ID"] = df_future["TEAM_ABBR"].map(teamid_by_abbr)

    # Check for unmapped opponents
    unmapped_opps = df_future[df_future["OPP_W_PCT"].isna()]["OPP_NAME"].unique()
    if len(unmapped_opps) > 0:
        print(f"  WARNING: Could not map these opponent names to W_PCT: {list(unmapped_opps)}")
        print(f"  These games will be excluded from SOS calculation.")
        print(f"  Known team names: {sorted(wpct_by_name.keys())}")

    unmapped_teams = df_future[df_future["TEAM_ID"].isna()]["TEAM_ABBR"].unique()
    if len(unmapped_teams) > 0:
        print(f"  WARNING: Could not map these team abbreviations to TEAM_ID: {list(unmapped_teams)}")

    df_future = df_future.dropna(subset=["TEAM_ID", "OPP_W_PCT"])

    sos = (
        df_future.groupby("TEAM_ID")
        .agg(SOS_AVG_OPP_WPCT=("OPP_W_PCT", "mean"))
        .reset_index()
    )

    print(f"  SOS computed for {len(sos)} teams.")
    return sos


# =========================================================
# 6. PLAYER STATS (NBA API, date-filtered)
# =========================================================
def get_player_stats(season, season_start, cutoff_date, min_gp):
    print("  Pulling player basic stats...")
    player_basic = call_with_retry(
        lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            date_from_nullable=season_start,
            date_to_nullable=cutoff_date,
            measure_type_detailed_defense="Base",
            per_mode_detailed="PerGame",
        ),
        label="player basic stats",
    )
    df_basic = player_basic.get_data_frames()[0]
    sleep_nba()

    print("  Pulling player advanced stats...")
    player_adv = call_with_retry(
        lambda: leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            date_from_nullable=season_start,
            date_to_nullable=cutoff_date,
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
        ),
        label="player advanced stats",
    )
    df_adv = player_adv.get_data_frames()[0]
    sleep_nba()

    adv_keep = ["PLAYER_ID", "OFF_RATING", "DEF_RATING", "NET_RATING", "PIE", "TS_PCT", "USG_PCT"]
    adv_keep = [c for c in adv_keep if c in df_adv.columns]
    df = df_basic.merge(df_adv[adv_keep], on="PLAYER_ID", how="left")

    if "GP" in df.columns:
        df = df[df["GP"] >= min_gp].copy()

    return df


def build_roster_features(df_players, metric, top_n):
    if metric not in df_players.columns:
        raise ValueError(f"Metric '{metric}' not in player data. Available: {list(df_players.columns)}")

    rows = []
    for team_id, group in df_players.groupby("TEAM_ID"):
        group = group.sort_values(metric, ascending=False)
        team_name = group["TEAM_NAME"].iloc[0] if "TEAM_NAME" in group.columns else None

        vals = group[metric].dropna().tolist()
        top_vals = vals[:top_n]

        while len(top_vals) < top_n:
            top_vals.append(np.nan)

        top3 = [v for v in top_vals[:3] if pd.notna(v)]
        next3 = [v for v in top_vals[3:6] if pd.notna(v)]
        all_top = [v for v in top_vals if pd.notna(v)]

        row = {
            "TEAM_ID": team_id,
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

        for i in range(top_n):
            row[f"{metric}_P{i+1}"] = top_vals[i]

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# 7. TREND FEATURES
# =========================================================
def add_trend_features(df):
    df = df.copy()

    if "RECENT_OFF_RATING" in df.columns and "OFF_RATING" in df.columns:
        df["OFF_RATING_TREND"] = df["RECENT_OFF_RATING"] - df["OFF_RATING"]

    if "RECENT_DEF_RATING" in df.columns and "DEF_RATING" in df.columns:
        df["DEF_RATING_TREND"] = df["RECENT_DEF_RATING"] - df["DEF_RATING"]

    if "RECENT_W_PCT" in df.columns and "W_PCT" in df.columns:
        df["W_PCT_TREND"] = df["RECENT_W_PCT"] - df["W_PCT"]

    return df


# =========================================================
# 8. MAIN BUILD
# =========================================================
def build_feature_table():
    print("Step 1: Team stats through cutoff")
    df = build_team_stats(SEASON, SEASON_START, CUTOFF_DATE)

    print("Step 2: Recent form")
    df_recent = get_recent_form(SEASON, RECENT_START, CUTOFF_DATE)
    df = df.merge(df_recent, on="TEAM_ID", how="left")

    print("Step 3: Home/away splits")
    df_splits = get_home_away_splits(SEASON, SEASON_START, CUTOFF_DATE)
    df = df.merge(df_splits, on="TEAM_ID", how="left")

    print("Step 4: Standings (computed from W_PCT)")
    df_standings = compute_standings(df)
    df = df.merge(df_standings, on="TEAM_ID", how="left")

    print("Step 5: Scraping schedules for SOS")
    df_schedules = scrape_all_schedules(BBREF_SEASON_END_YEAR)
    df_sos = compute_sos_from_schedules(df_schedules, CUTOFF_DATE, df)
    df = df.merge(df_sos, on="TEAM_ID", how="left")

    # Wait before hitting NBA API again after all the BBRef scraping
    print(f"\n  Waiting {POST_BBREF_WAIT}s before NBA API player calls...")
    time.sleep(POST_BBREF_WAIT)

    print("Step 6: Player stats through cutoff")
    df_players = get_player_stats(SEASON, SEASON_START, CUTOFF_DATE, MIN_GAMES_PLAYED)

    print("Step 7: Building roster features")
    df_roster = build_roster_features(df_players, PLAYER_METRIC, TOP_N_PLAYERS)
    df = df.merge(df_roster, on="TEAM_ID", how="left")

    print("Step 8: Engineering trend features")
    df = add_trend_features(df)

    # Final column ordering
    feature_order = [
        "TEAM_ID", "TEAM_NAME",
        "W_PCT", "OFF_RATING", "DEF_RATING", "PACE",
        "PT_DIFF_PG", "PYTH_W_PCT", "LUCK_FACTOR",
        "RECENT_W_PCT", "RECENT_OFF_RATING", "RECENT_DEF_RATING",
        "W_PCT_TREND", "OFF_RATING_TREND", "DEF_RATING_TREND",
        "HOME_W_PCT", "AWAY_W_PCT",
        "CONFERENCE", "IS_EAST", "CONF_RANK",
        "GB_3_SEED_WPCT", "GB_6_SEED_WPCT", "GB_10_SEED_WPCT",
        "GAMES_REMAINING", "SOS_AVG_OPP_WPCT",
        f"TOP3_{PLAYER_METRIC}_AVG",
        f"TOP{TOP_N_PLAYERS}_{PLAYER_METRIC}_AVG",
        f"TOP3_{PLAYER_METRIC}_SUM",
        f"NEXT3_{PLAYER_METRIC}_AVG",
        f"{PLAYER_METRIC}_DROPOFF",
        f"{PLAYER_METRIC}_STD",
        f"NUM_PLAYERS_{PLAYER_METRIC}_POSITIVE",
    ] + [f"{PLAYER_METRIC}_P{i}" for i in range(1, TOP_N_PLAYERS + 1)]

    final_cols = [c for c in feature_order if c in df.columns]
    df_final = df[final_cols].copy()

    return df_final


# =========================================================
# 9. MULTI-SEASON LOOP
# =========================================================
SEASON_CONFIGS = {
    "2015-16": {"start": "10/27/2015", "cutoff": "02/11/2016", "recent": "01/01/2016", "bbref_year": 2016},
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

        SEASON = szn
        SEASON_START = cfg["start"]
        CUTOFF_DATE = cfg["cutoff"]
        RECENT_START = cfg["recent"]
        BBREF_SEASON_END_YEAR = cfg["bbref_year"]
        OUTPUT_FILE = f"nba_deadline_features_v4_{szn}.csv"

        try:
            df = build_feature_table()
            df["SEASON"] = szn
            all_dfs.append(df)

            df.to_csv(OUTPUT_FILE, index=False)
            print(f"  Saved: {OUTPUT_FILE}")
        except Exception as e:
            print(f"  ERROR building {szn}: {e}")
            import traceback
            traceback.print_exc()

        # Wait between seasons
        if szn != seasons[-1]:
            print(f"\n  Waiting 30s before next season...")
            time.sleep(30)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        combined_file = "nba_deadline_features_v4_ALL.csv"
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
    df = build_multi_season([
        "2015-16",
        "2016-17",
        "2017-18",
        "2018-19",
        "2019-20",
        "2020-21",
        "2021-22",
        "2022-23",
        "2023-24",
        "2024-25",
    ])

    print("\nPreview:")
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Columns: {list(df.columns)}")