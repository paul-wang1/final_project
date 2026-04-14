"""
Combined NBA trade-deadline feature builder

What this script does:
1. Pulls team-level deadline snapshot stats from nba_api
2. Pulls recent-form stats from nba_api
3. Pulls standings context from nba_api
4. Pulls remaining-schedule strength from nba_api
5. Scrapes Basketball Reference advanced player stats (BPM/VORP/etc.)
6. Builds team roster summary features from BBRef player data
7. Merges everything into one ML-ready dataset

Dependencies:
    pip install nba_api pandas numpy requests lxml html5lib

Notes:
- Team data is date-filtered to the cutoff date.
- BBRef BPM is season-level, used as a talent proxy.
- For traded players, this keeps the TOT row when present.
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
    leaguegamefinder,
)

# =========================================================
# USER INPUTS
# =========================================================
SEASON = "2024-25"               # format YYYY-YY
SEASON_START = "10/22/2024"      # MM/DD/YYYY
CUTOFF_DATE = "02/06/2025"       # MM/DD/YYYY
RECENT_START = "01/01/2025"      # MM/DD/YYYY

# Basketball Reference page uses end year of season:
# 2024-25 -> 2025
BBREF_SEASON_END_YEAR = 2025

TOP_N_PLAYERS = 8
MIN_GAMES_PLAYED = 15

# Choose one BBRef metric for player sorting
BBREF_PLAYER_METRIC = "BPM"      # good options: BPM, VORP, WS, WS/48

# API politeness
NBA_API_SLEEP = 0.6
BBREF_SLEEP = 3.0

OUTPUT_FILE = f"nba_combined_trade_deadline_features_{SEASON}.csv"

# =========================================================
# TEAM ABBR MAPPING
# BBRef team abbreviations -> NBA API team names
# =========================================================
BBREF_ABBR_TO_TEAM_NAME = {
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
    "NOK": "New Orleans/Oklahoma City Hornets",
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


def sleep_nba() -> None:
    time.sleep(NBA_API_SLEEP)


def sleep_bbref() -> None:
    time.sleep(BBREF_SLEEP)


def safe_merge(left: pd.DataFrame, right: pd.DataFrame, on: list[str], how: str = "left") -> pd.DataFrame:
    return left.merge(right, on=on, how=how)


# =========================================================
# NBA API TEAM DATA
# =========================================================
def get_team_stats(season: str, season_start: str, cutoff_date: str) -> pd.DataFrame:
    """Pull team basic + advanced stats through cutoff date."""
    team_basic = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
    )
    df_team_basic = team_basic.get_data_frames()[0]
    sleep_nba()

    team_advanced = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="PerGame",
    )
    df_team_advanced = team_advanced.get_data_frames()[0]
    sleep_nba()

    keep_adv = [
        "TEAM_ID",
        "OFF_RATING",
        "DEF_RATING",
        "NET_RATING",
        "PACE",
        "PIE",
    ]

    df = df_team_basic.merge(df_team_advanced[keep_adv], on="TEAM_ID", how="left")
    return df


def get_recent_team_stats(season: str, recent_start: str, cutoff_date: str) -> pd.DataFrame:
    """Pull recent team form between recent_start and cutoff."""
    recent_basic = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=recent_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
    )
    df_recent_basic = recent_basic.get_data_frames()[0]
    sleep_nba()

    recent_adv = leaguedashteamstats.LeagueDashTeamStats(
        season=season,
        date_from_nullable=recent_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Advanced",
        per_mode_detailed="PerGame",
    )
    df_recent_adv = recent_adv.get_data_frames()[0]
    sleep_nba()

    df_recent = df_recent_basic[["TEAM_ID", "W", "L", "W_PCT"]].copy()
    df_recent = df_recent.rename(
        columns={
            "W": "RECENT_W",
            "L": "RECENT_L",
            "W_PCT": "RECENT_W_PCT",
        }
    )

    if "NET_RATING" in df_recent_adv.columns:
        df_recent = df_recent.merge(
            df_recent_adv[["TEAM_ID", "NET_RATING"]].rename(columns={"NET_RATING": "RECENT_NET_RATING"}),
            on="TEAM_ID",
            how="left",
        )

    return df_recent


def get_standings_context(season: str) -> pd.DataFrame:
    """
    Pull standings and compute conference context.
    We compute conference rank and relative distance to seeds 3, 6, and 10 using WinPCT.
    """
    standings = leaguestandings.LeagueStandings(season=season)
    df = standings.get_data_frames()[0]
    sleep_nba()

    rename_map = {}
    if "TeamID" in df.columns:
        rename_map["TeamID"] = "TEAM_ID"
    if "TeamName" in df.columns:
        rename_map["TeamName"] = "TEAM_NAME"
    if "Conference" in df.columns:
        rename_map["Conference"] = "CONFERENCE"
    if "PlayoffRank" in df.columns:
        rename_map["PlayoffRank"] = "CONF_RANK"

    df = df.rename(columns=rename_map)

    required = ["TEAM_ID", "TEAM_NAME", "CONFERENCE", "CONF_RANK", "WinPCT"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing standings columns: {missing}. Available: {list(df.columns)}")

    out_rows = []

    for conf, conf_df in df.groupby("CONFERENCE"):
        conf_df = conf_df.sort_values("CONF_RANK").copy()

        def get_seed_wpct(seed: int) -> Optional[float]:
            seed_vals = conf_df.loc[conf_df["CONF_RANK"] == seed, "WinPCT"]
            if len(seed_vals) == 0:
                return None
            return float(seed_vals.iloc[0])

        wpct_3 = get_seed_wpct(3)
        wpct_6 = get_seed_wpct(6)
        wpct_10 = get_seed_wpct(10)

        for _, row in conf_df.iterrows():
            team_wpct = float(row["WinPCT"])
            out_rows.append(
                {
                    "TEAM_ID": row["TEAM_ID"],
                    "CONFERENCE": row["CONFERENCE"],
                    "CONF_RANK": row["CONF_RANK"],
                    "IS_EAST": 1 if str(row["CONFERENCE"]).lower() == "east" else 0,
                    "GB_3_SEED_WPCT": np.nan if wpct_3 is None else (wpct_3 - team_wpct),
                    "GB_6_SEED_WPCT": np.nan if wpct_6 is None else (wpct_6 - team_wpct),
                    "GB_10_SEED_WPCT": np.nan if wpct_10 is None else (wpct_10 - team_wpct),
                }
            )

    return pd.DataFrame(out_rows)


def get_remaining_schedule_strength(
    season: str,
    cutoff_date: str,
    df_team_stats: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute remaining schedule strength after the cutoff.
    Uses avg opponent win% as of cutoff and number of remaining games.
    """
    gamefinder = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        league_id_nullable="00",
    )
    df_games = gamefinder.get_data_frames()[0]
    sleep_nba()

    if "GAME_DATE" not in df_games.columns:
        raise ValueError("GAME_DATE not found in LeagueGameFinder output.")

    df_games = df_games.copy()
    df_games["GAME_DATE"] = pd.to_datetime(df_games["GAME_DATE"])
    cutoff_dt = pd.to_datetime(cutoff_date)

    # Only future games after the cutoff
    df_future = df_games[df_games["GAME_DATE"] > cutoff_dt].copy()

    if df_future.empty:
        # If endpoint only returns played games for your season, schedule strength may need another method
        print("Warning: no future games found in LeagueGameFinder output. SOS features will be empty.")
        return pd.DataFrame(columns=["TEAM_ID", "AVG_OPP_W_PCT_REMAINING", "GAMES_REMAINING"])

    team_wpct_map = df_team_stats.set_index("TEAM_ID")["W_PCT"].to_dict()

    # Pair each team entry with the opponent entry via GAME_ID
    opp_df = df_future[["GAME_ID", "TEAM_ID"]].rename(columns={"TEAM_ID": "OPP_TEAM_ID"})
    merged = df_future.merge(opp_df, on="GAME_ID", how="left")
    merged = merged[merged["TEAM_ID"] != merged["OPP_TEAM_ID"]].copy()

    merged["OPP_W_PCT"] = merged["OPP_TEAM_ID"].map(team_wpct_map)

    df_sos = (
        merged.groupby("TEAM_ID")
        .agg(
            AVG_OPP_W_PCT_REMAINING=("OPP_W_PCT", "mean"),
            GAMES_REMAINING=("GAME_ID", "nunique"),
        )
        .reset_index()
    )

    return df_sos


# =========================================================
# BASKETBALL REFERENCE PLAYER DATA
# =========================================================
def get_bbref_advanced_stats(season_end_year: int) -> pd.DataFrame:
    """
    Scrape Basketball Reference advanced stats table.
    """
    url = f"https://www.basketball-reference.com/leagues/NBA_{season_end_year}_advanced.html"
    print(f"Fetching Basketball Reference advanced stats from: {url}")

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    sleep_bbref()

    tables = pd.read_html(StringIO(response.text))

    df = None
    for table in tables:
        temp = table.copy()

        if isinstance(temp.columns, pd.MultiIndex):
            temp.columns = [
                col[-1] if isinstance(col, tuple) else col
                for col in temp.columns
            ]

        temp.columns = [str(c).strip() for c in temp.columns]

        # Normalize Basketball Reference naming
        if "Team" in temp.columns and "Tm" not in temp.columns:
            temp = temp.rename(columns={"Team": "Tm"})

        if "Player" in temp.columns and "BPM" in temp.columns:
            df = temp
            break

    if df is None:
        raise ValueError("Could not find Basketball Reference advanced stats table.")

    print("BBRef columns found:")
    print(df.columns.tolist())

    df = df[df["Player"] != "Player"].copy()
    df = df[df["Player"].notna()].copy()

    keep_cols = [
        "Player", "Pos", "Tm", "G", "MP",
        "PER", "TS%", "USG%", "OWS", "DWS", "WS", "WS/48",
        "OBPM", "DBPM", "BPM", "VORP"
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    for col in df.columns:
        if col not in ["Player", "Pos", "Tm"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

def keep_tot_rows(df_bbref: pd.DataFrame) -> pd.DataFrame:
    """
    Keep TOT row for traded players if present, otherwise keep the player's lone row.
    """
    if "Tm" not in df_bbref.columns:
        raise ValueError(
            f"'Tm' column not found in BBRef dataframe. Columns are: {df_bbref.columns.tolist()}"
        )

    rows = []

    for player, group in df_bbref.groupby("Player", sort=False):
        tot_rows = group[group["Tm"] == "TOT"]
        if not tot_rows.empty:
            rows.append(tot_rows.iloc[0])
        else:
            rows.append(group.iloc[0])

    return pd.DataFrame(rows).reset_index(drop=True)


def filter_bbref_players(df_bbref: pd.DataFrame, min_games_played: int) -> pd.DataFrame:
    """Filter out players with too few games."""
    df = df_bbref.copy()

    if "G" in df.columns:
        df = df[df["G"] >= min_games_played].copy()

    # Remove league aggregate / non-team rows if any sneak in
    df = df[df["Tm"].notna()].copy()
    df = df[df["Tm"] != "TOT"].copy()  # temporary cleanup before team mapping if desired

    return df


def assign_players_to_teams_from_nba_api(
    df_player_api: pd.DataFrame,
    df_bbref: pd.DataFrame,
) -> pd.DataFrame:
    """
    Best practical merge:
    - Use Basketball Reference advanced stats for BPM/VORP
    - Use nba_api player table for actual team assignment at cutoff date
    - Merge on player name

    This is the cleanest way to get deadline team assignment while still using BBRef metrics.
    """
    df_api = df_player_api.copy()
    df_br = df_bbref.copy()

    # Standardize name columns
    possible_api_name_cols = ["PLAYER_NAME", "PLAYER_NAME_LAST_FIRST", "NICKNAME"]
    api_name_col = None
    for c in possible_api_name_cols:
        if c in df_api.columns:
            api_name_col = c
            break

    if api_name_col is None:
        raise ValueError(f"Could not find player name column in nba_api player data. Columns: {list(df_api.columns)}")

    df_api = df_api.rename(columns={api_name_col: "Player"})
    df_api["Player"] = df_api["Player"].astype(str).str.strip()
    df_br["Player"] = df_br["Player"].astype(str).str.strip()

    # Keep team assignment from nba_api at cutoff
    keep_api_cols = ["Player", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME"]
    keep_api_cols = [c for c in keep_api_cols if c in df_api.columns]
    df_api = df_api[keep_api_cols].drop_duplicates(subset=["Player"])

    # Merge advanced BBRef metrics onto cutoff-date team assignments
    df_merged = df_api.merge(df_br, on="Player", how="inner")

    return df_merged


def get_player_api_table_for_team_assignment(
    season: str,
    season_start: str,
    cutoff_date: str,
    min_games_played: int,
) -> pd.DataFrame:
    """
    Pull player table from nba_api so we know each player's team as of cutoff date.
    """
    player_basic = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        date_from_nullable=season_start,
        date_to_nullable=cutoff_date,
        measure_type_detailed_defense="Base",
        per_mode_detailed="PerGame",
    )
    df_player_basic = player_basic.get_data_frames()[0]
    sleep_nba()

    if "GP" in df_player_basic.columns:
        df_player_basic = df_player_basic[df_player_basic["GP"] >= min_games_played].copy()

    return df_player_basic


def build_roster_features_from_bbref(
    df_players_team_assigned: pd.DataFrame,
    metric: str,
    top_n: int,
) -> pd.DataFrame:
    """
    Build fixed-length team roster features from BBRef metrics.
    """
    if metric not in df_players_team_assigned.columns:
        raise ValueError(f"Metric {metric} not found. Available columns: {list(df_players_team_assigned.columns)}")

    rows = []

    for team_id, group in df_players_team_assigned.groupby("TEAM_ID"):
        group = group.sort_values(metric, ascending=False).copy()
        team_name = group["TEAM_NAME"].iloc[0] if "TEAM_NAME" in group.columns else None

        vals = group[metric].dropna().tolist()
        top_vals = vals[:top_n]

        while len(top_vals) < top_n:
            top_vals.append(np.nan)

        top3 = [v for v in top_vals[:3] if pd.notna(v)]
        next3 = [v for v in top_vals[3:6] if pd.notna(v)]
        top6 = [v for v in top_vals[:6] if pd.notna(v)]

        row = {
            "TEAM_ID": team_id,
            "TEAM_NAME_FROM_PLAYERS": team_name,
            f"TOP3_{metric}_SUM": np.nansum(top3) if top3 else np.nan,
            f"TOP6_{metric}_SUM": np.nansum(top6) if top6 else np.nan,
            f"TOP3_{metric}_AVG": np.nanmean(top3) if top3 else np.nan,
            f"NEXT3_{metric}_AVG": np.nanmean(next3) if next3 else np.nan,
            f"{metric}_DROPOFF_TOP3_NEXT3": (
                (np.nanmean(top3) - np.nanmean(next3)) if top3 and next3 else np.nan
            ),
            f"NUM_PLAYERS_{metric}_GT_0": int(np.sum(group[metric].fillna(-999) > 0)),
        }

        for i in range(top_n):
            row[f"{metric}_PLAYER_{i+1}"] = top_vals[i]

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# FINAL BUILD
# =========================================================
def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add a few extra engineered fields."""
    df = df.copy()

    if "W_PCT" in df.columns:
        df["WIN_PCT"] = df["W_PCT"]

    if "RECENT_NET_RATING" in df.columns and "NET_RATING" in df.columns:
        df["NET_RATING_DELTA"] = df["RECENT_NET_RATING"] - df["NET_RATING"]

    return df


def build_feature_table() -> pd.DataFrame:
    print("Step 1: Team deadline stats")
    df_teams = get_team_stats(SEASON, SEASON_START, CUTOFF_DATE)

    print("Step 2: Recent team form")
    df_recent = get_recent_team_stats(SEASON, RECENT_START, CUTOFF_DATE)

    print("Step 3: Standings context")
    df_standings = get_standings_context(SEASON)

    print("Step 4: Remaining schedule strength")
    df_sos = get_remaining_schedule_strength(SEASON, CUTOFF_DATE, df_teams)

    print("Step 5: NBA API player table for cutoff-date team assignment")
    df_player_api = get_player_api_table_for_team_assignment(
        SEASON,
        SEASON_START,
        CUTOFF_DATE,
        MIN_GAMES_PLAYED,
    )

    print("Step 6: Basketball Reference advanced player stats")
    df_bbref = get_bbref_advanced_stats(BBREF_SEASON_END_YEAR)

    # Keep TOT rows first, then merge by name to nba_api cutoff-date teams
    print("Step 7: Cleaning BBRef player data")
    df_bbref = keep_tot_rows(df_bbref)

    print("Step 8: Assigning BBRef player metrics to cutoff-date teams")
    df_players_team_assigned = assign_players_to_teams_from_nba_api(df_player_api, df_bbref)

    print("Step 9: Building roster summary features")
    df_roster = build_roster_features_from_bbref(
        df_players_team_assigned,
        metric=BBREF_PLAYER_METRIC,
        top_n=TOP_N_PLAYERS,
    )

    print("Step 10: Merging all team-level features")
    df = df_teams.copy()
    df = safe_merge(df, df_recent, on=["TEAM_ID"], how="left")
    df = safe_merge(df, df_standings, on=["TEAM_ID"], how="left")
    df = safe_merge(df, df_sos, on=["TEAM_ID"], how="left")
    df = safe_merge(df, df_roster, on=["TEAM_ID"], how="left")

    df = clean_and_engineer(df)

    # Nice final column ordering
    feature_cols = [
        "TEAM_ID",
        "TEAM_NAME",
        "SEASON_YEAR",
        "WIN_PCT",
        "W",
        "L",
        "OFF_RATING",
        "DEF_RATING",
        "NET_RATING",
        "PACE",
        "RECENT_W",
        "RECENT_L",
        "RECENT_W_PCT",
        "RECENT_NET_RATING",
        "NET_RATING_DELTA",
        "CONFERENCE",
        "IS_EAST",
        "CONF_RANK",
        "GB_3_SEED_WPCT",
        "GB_6_SEED_WPCT",
        "GB_10_SEED_WPCT",
        "AVG_OPP_W_PCT_REMAINING",
        "GAMES_REMAINING",
        f"TOP3_{BBREF_PLAYER_METRIC}_SUM",
        f"TOP6_{BBREF_PLAYER_METRIC}_SUM",
        f"TOP3_{BBREF_PLAYER_METRIC}_AVG",
        f"NEXT3_{BBREF_PLAYER_METRIC}_AVG",
        f"{BBREF_PLAYER_METRIC}_DROPOFF_TOP3_NEXT3",
        f"NUM_PLAYERS_{BBREF_PLAYER_METRIC}_GT_0",
    ] + [f"{BBREF_PLAYER_METRIC}_PLAYER_{i}" for i in range(1, TOP_N_PLAYERS + 1)]

    final_cols = [c for c in feature_cols if c in df.columns]
    df_final = df[final_cols].copy()

    return df_final


if __name__ == "__main__":
    df_final = build_feature_table()

    print("\nPreview:")
    print(df_final.head())

    df_final.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved final dataset to: {OUTPUT_FILE}")