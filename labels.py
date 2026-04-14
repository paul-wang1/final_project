"""
NBA End-of-Season Labels + Merge with Feature Data

This script:
1. Defines end-of-season conference seeds for each team (2015-16 through 2024-25)
2. Fixes team name mismatches (e.g. "Los Angeles Clippers" -> "LA Clippers")
3. Merges labels onto the feature CSV produced by the v4 scraper
4. Outputs a single ML-ready CSV with features + target variable (FINAL_SEED)

Usage:
    python labels_and_merge.py

Inputs:
    - nba_deadline_features_v4_ALL.csv (from the v4 scraper)

Outputs:
    - nba_ml_ready.csv (features + FINAL_SEED column)
"""

import pandas as pd
import sys

# =========================================================
# FEATURE DATA FILE
# =========================================================
FEATURE_FILE = "nba_deadline_features_v4_ALL.csv"
OUTPUT_FILE = "nba_ml_ready.csv"

# =========================================================
# END-OF-SEASON SEEDS BY TEAM AND SEASON
# =========================================================
DATA = {
    "2015-16": {
        "Cleveland Cavaliers": (1, "East"), "Toronto Raptors": (2, "East"),
        "Miami Heat": (3, "East"), "Atlanta Hawks": (4, "East"),
        "Boston Celtics": (5, "East"), "Charlotte Hornets": (6, "East"),
        "Indiana Pacers": (7, "East"), "Detroit Pistons": (8, "East"),
        "Washington Wizards": (9, "East"), "Chicago Bulls": (10, "East"),
        "Milwaukee Bucks": (11, "East"), "Brooklyn Nets": (12, "East"),
        "Orlando Magic": (13, "East"), "New York Knicks": (14, "East"),
        "Philadelphia 76ers": (15, "East"),
        "Golden State Warriors": (1, "West"), "San Antonio Spurs": (2, "West"),
        "Oklahoma City Thunder": (3, "West"), "Los Angeles Clippers": (4, "West"),
        "Portland Trail Blazers": (5, "West"), "Dallas Mavericks": (6, "West"),
        "Memphis Grizzlies": (7, "West"), "Houston Rockets": (8, "West"),
        "Sacramento Kings": (9, "West"), "Utah Jazz": (10, "West"),
        "New Orleans Pelicans": (11, "West"), "Denver Nuggets": (12, "West"),
        "Minnesota Timberwolves": (13, "West"), "Los Angeles Lakers": (14, "West"),
        "Phoenix Suns": (15, "West"),
    },
    "2016-17": {
        "Boston Celtics": (1, "East"), "Cleveland Cavaliers": (2, "East"),
        "Washington Wizards": (3, "East"), "Toronto Raptors": (4, "East"),
        "Miami Heat": (5, "East"), "Milwaukee Bucks": (6, "East"),
        "Indiana Pacers": (7, "East"), "Chicago Bulls": (8, "East"),
        "Atlanta Hawks": (9, "East"), "Detroit Pistons": (10, "East"),
        "Charlotte Hornets": (11, "East"), "New York Knicks": (12, "East"),
        "Brooklyn Nets": (13, "East"), "Orlando Magic": (14, "East"),
        "Philadelphia 76ers": (15, "East"),
        "Golden State Warriors": (1, "West"), "San Antonio Spurs": (2, "West"),
        "Houston Rockets": (3, "West"), "Utah Jazz": (4, "West"),
        "Los Angeles Clippers": (5, "West"), "Oklahoma City Thunder": (6, "West"),
        "Memphis Grizzlies": (7, "West"), "Portland Trail Blazers": (8, "West"),
        "Denver Nuggets": (9, "West"), "New Orleans Pelicans": (10, "West"),
        "Dallas Mavericks": (11, "West"), "Sacramento Kings": (12, "West"),
        "Minnesota Timberwolves": (13, "West"), "Los Angeles Lakers": (14, "West"),
        "Phoenix Suns": (15, "West"),
    },
    "2017-18": {
        "Toronto Raptors": (1, "East"), "Boston Celtics": (2, "East"),
        "Philadelphia 76ers": (3, "East"), "Cleveland Cavaliers": (4, "East"),
        "Indiana Pacers": (5, "East"), "Miami Heat": (6, "East"),
        "Milwaukee Bucks": (7, "East"), "Washington Wizards": (8, "East"),
        "Detroit Pistons": (9, "East"), "Charlotte Hornets": (10, "East"),
        "New York Knicks": (11, "East"), "Chicago Bulls": (12, "East"),
        "Brooklyn Nets": (13, "East"), "Orlando Magic": (14, "East"),
        "Atlanta Hawks": (15, "East"),
        "Houston Rockets": (1, "West"), "Golden State Warriors": (2, "West"),
        "Portland Trail Blazers": (3, "West"), "Utah Jazz": (4, "West"),
        "Oklahoma City Thunder": (5, "West"), "New Orleans Pelicans": (6, "West"),
        "San Antonio Spurs": (7, "West"), "Minnesota Timberwolves": (8, "West"),
        "Denver Nuggets": (9, "West"), "Los Angeles Clippers": (10, "West"),
        "Los Angeles Lakers": (11, "West"), "Sacramento Kings": (12, "West"),
        "Dallas Mavericks": (13, "West"), "Memphis Grizzlies": (14, "West"),
        "Phoenix Suns": (15, "West"),
    },
    "2018-19": {
        "Milwaukee Bucks": (1, "East"), "Toronto Raptors": (2, "East"),
        "Philadelphia 76ers": (3, "East"), "Boston Celtics": (4, "East"),
        "Indiana Pacers": (5, "East"), "Brooklyn Nets": (6, "East"),
        "Orlando Magic": (7, "East"), "Detroit Pistons": (8, "East"),
        "Charlotte Hornets": (9, "East"), "Miami Heat": (10, "East"),
        "Washington Wizards": (11, "East"), "Chicago Bulls": (12, "East"),
        "Atlanta Hawks": (13, "East"), "New York Knicks": (14, "East"),
        "Cleveland Cavaliers": (15, "East"),
        "Golden State Warriors": (1, "West"), "Denver Nuggets": (2, "West"),
        "Portland Trail Blazers": (3, "West"), "Houston Rockets": (4, "West"),
        "Utah Jazz": (5, "West"), "Oklahoma City Thunder": (6, "West"),
        "San Antonio Spurs": (7, "West"), "Los Angeles Clippers": (8, "West"),
        "Sacramento Kings": (9, "West"), "Los Angeles Lakers": (10, "West"),
        "Minnesota Timberwolves": (11, "West"), "Memphis Grizzlies": (12, "West"),
        "New Orleans Pelicans": (13, "West"), "Dallas Mavericks": (14, "West"),
        "Phoenix Suns": (15, "West"),
    },
    "2019-20": {
        "Milwaukee Bucks": (1, "East"), "Toronto Raptors": (2, "East"),
        "Boston Celtics": (3, "East"), "Indiana Pacers": (4, "East"),
        "Miami Heat": (5, "East"), "Philadelphia 76ers": (6, "East"),
        "Brooklyn Nets": (7, "East"), "Orlando Magic": (8, "East"),
        "Washington Wizards": (9, "East"), "Chicago Bulls": (10, "East"),
        "Charlotte Hornets": (11, "East"), "New York Knicks": (12, "East"),
        "Detroit Pistons": (13, "East"), "Atlanta Hawks": (14, "East"),
        "Cleveland Cavaliers": (15, "East"),
        "Los Angeles Lakers": (1, "West"), "Los Angeles Clippers": (2, "West"),
        "Denver Nuggets": (3, "West"), "Houston Rockets": (4, "West"),
        "Oklahoma City Thunder": (5, "West"), "Utah Jazz": (6, "West"),
        "Dallas Mavericks": (7, "West"), "Memphis Grizzlies": (8, "West"),
        "Portland Trail Blazers": (9, "West"), "New Orleans Pelicans": (10, "West"),
        "Sacramento Kings": (11, "West"), "San Antonio Spurs": (12, "West"),
        "Phoenix Suns": (13, "West"), "Minnesota Timberwolves": (14, "West"),
        "Golden State Warriors": (15, "West"),
    },
    "2020-21": {
        "Philadelphia 76ers": (1, "East"), "Brooklyn Nets": (2, "East"),
        "Milwaukee Bucks": (3, "East"), "New York Knicks": (4, "East"),
        "Atlanta Hawks": (5, "East"), "Miami Heat": (6, "East"),
        "Boston Celtics": (7, "East"), "Washington Wizards": (8, "East"),
        "Indiana Pacers": (9, "East"), "Charlotte Hornets": (10, "East"),
        "Chicago Bulls": (11, "East"), "Toronto Raptors": (12, "East"),
        "Cleveland Cavaliers": (13, "East"), "Detroit Pistons": (14, "East"),
        "Orlando Magic": (15, "East"),
        "Utah Jazz": (1, "West"), "Phoenix Suns": (2, "West"),
        "Denver Nuggets": (3, "West"), "Los Angeles Clippers": (4, "West"),
        "Dallas Mavericks": (5, "West"), "Portland Trail Blazers": (6, "West"),
        "Los Angeles Lakers": (7, "West"), "Memphis Grizzlies": (8, "West"),
        "Golden State Warriors": (9, "West"), "San Antonio Spurs": (10, "West"),
        "New Orleans Pelicans": (11, "West"), "Sacramento Kings": (12, "West"),
        "Oklahoma City Thunder": (13, "West"), "Minnesota Timberwolves": (14, "West"),
        "Houston Rockets": (15, "West"),
    },
    "2021-22": {
        "Miami Heat": (1, "East"), "Boston Celtics": (2, "East"),
        "Milwaukee Bucks": (3, "East"), "Philadelphia 76ers": (4, "East"),
        "Toronto Raptors": (5, "East"), "Brooklyn Nets": (6, "East"),
        "Chicago Bulls": (7, "East"), "Atlanta Hawks": (8, "East"),
        "Cleveland Cavaliers": (9, "East"), "Charlotte Hornets": (10, "East"),
        "New York Knicks": (11, "East"), "Washington Wizards": (12, "East"),
        "Indiana Pacers": (13, "East"), "Orlando Magic": (14, "East"),
        "Detroit Pistons": (15, "East"),
        "Phoenix Suns": (1, "West"), "Memphis Grizzlies": (2, "West"),
        "Golden State Warriors": (3, "West"), "Dallas Mavericks": (4, "West"),
        "Utah Jazz": (5, "West"), "Denver Nuggets": (6, "West"),
        "Minnesota Timberwolves": (7, "West"), "Los Angeles Clippers": (8, "West"),
        "New Orleans Pelicans": (9, "West"), "San Antonio Spurs": (10, "West"),
        "Los Angeles Lakers": (11, "West"), "Sacramento Kings": (12, "West"),
        "Portland Trail Blazers": (13, "West"), "Oklahoma City Thunder": (14, "West"),
        "Houston Rockets": (15, "West"),
    },
    "2022-23": {
        "Milwaukee Bucks": (1, "East"), "Boston Celtics": (2, "East"),
        "Philadelphia 76ers": (3, "East"), "Cleveland Cavaliers": (4, "East"),
        "New York Knicks": (5, "East"), "Brooklyn Nets": (6, "East"),
        "Miami Heat": (7, "East"), "Atlanta Hawks": (8, "East"),
        "Toronto Raptors": (9, "East"), "Chicago Bulls": (10, "East"),
        "Indiana Pacers": (11, "East"), "Washington Wizards": (12, "East"),
        "Orlando Magic": (13, "East"), "Charlotte Hornets": (14, "East"),
        "Detroit Pistons": (15, "East"),
        "Denver Nuggets": (1, "West"), "Memphis Grizzlies": (2, "West"),
        "Sacramento Kings": (3, "West"), "Phoenix Suns": (4, "West"),
        "Los Angeles Clippers": (5, "West"), "Golden State Warriors": (6, "West"),
        "Los Angeles Lakers": (7, "West"), "Minnesota Timberwolves": (8, "West"),
        "New Orleans Pelicans": (9, "West"), "Oklahoma City Thunder": (10, "West"),
        "Utah Jazz": (11, "West"), "Dallas Mavericks": (12, "West"),
        "Portland Trail Blazers": (13, "West"), "San Antonio Spurs": (14, "West"),
        "Houston Rockets": (15, "West"),
    },
    "2023-24": {
        "Boston Celtics": (1, "East"), "New York Knicks": (2, "East"),
        "Milwaukee Bucks": (3, "East"), "Cleveland Cavaliers": (4, "East"),
        "Orlando Magic": (5, "East"), "Indiana Pacers": (6, "East"),
        "Miami Heat": (7, "East"), "Philadelphia 76ers": (8, "East"),
        "Chicago Bulls": (9, "East"), "Atlanta Hawks": (10, "East"),
        "Brooklyn Nets": (11, "East"), "Toronto Raptors": (12, "East"),
        "Charlotte Hornets": (13, "East"), "Washington Wizards": (14, "East"),
        "Detroit Pistons": (15, "East"),
        "Oklahoma City Thunder": (1, "West"), "Denver Nuggets": (2, "West"),
        "Minnesota Timberwolves": (3, "West"), "Los Angeles Clippers": (4, "West"),
        "Dallas Mavericks": (5, "West"), "New Orleans Pelicans": (6, "West"),
        "Los Angeles Lakers": (7, "West"), "Golden State Warriors": (8, "West"),
        "Sacramento Kings": (9, "West"), "Phoenix Suns": (10, "West"),
        "Houston Rockets": (11, "West"), "Utah Jazz": (12, "West"),
        "Memphis Grizzlies": (13, "West"), "Portland Trail Blazers": (14, "West"),
        "San Antonio Spurs": (15, "West"),
    },
    "2024-25": {
        "Cleveland Cavaliers": (1, "East"), "Boston Celtics": (2, "East"),
        "New York Knicks": (3, "East"), "Milwaukee Bucks": (4, "East"),
        "Orlando Magic": (5, "East"), "Indiana Pacers": (6, "East"),
        "Miami Heat": (7, "East"), "Atlanta Hawks": (8, "East"),
        "Chicago Bulls": (9, "East"), "Toronto Raptors": (10, "East"),
        "Brooklyn Nets": (11, "East"), "Charlotte Hornets": (12, "East"),
        "Philadelphia 76ers": (13, "East"), "Washington Wizards": (14, "East"),
        "Detroit Pistons": (15, "East"),
        "Oklahoma City Thunder": (1, "West"), "Houston Rockets": (2, "West"),
        "Los Angeles Lakers": (3, "West"), "Denver Nuggets": (4, "West"),
        "Los Angeles Clippers": (5, "West"), "Golden State Warriors": (6, "West"),
        "Dallas Mavericks": (7, "West"), "Memphis Grizzlies": (8, "West"),
        "Sacramento Kings": (9, "West"), "Minnesota Timberwolves": (10, "West"),
        "Phoenix Suns": (11, "West"), "Utah Jazz": (12, "West"),
        "New Orleans Pelicans": (13, "West"), "Portland Trail Blazers": (14, "West"),
        "San Antonio Spurs": (15, "West"),
    },
}

# =========================================================
# NAME FIXES
# Labels data uses some names that differ from NBA API TEAM_NAME.
# This maps label names -> NBA API names.
# =========================================================
NAME_FIXES = {
    "Los Angeles Clippers": "LA Clippers",
}


def get_labels() -> pd.DataFrame:
    """Build labels dataframe with FINAL_SEED as target variable."""
    rows = []
    for season, teams in DATA.items():
        for team, (seed, conf) in teams.items():
            # Fix team name to match NBA API
            team_fixed = NAME_FIXES.get(team, team)
            rows.append({
                "TEAM_NAME": team_fixed,
                "SEASON": season,
                "FINAL_CONF": conf,
                "FINAL_SEED": seed,
            })

    df = pd.DataFrame(rows)
    return df.sort_values(["SEASON", "FINAL_CONF", "FINAL_SEED"]).reset_index(drop=True)


def merge_features_and_labels(df_features, df_labels):
    """
    Merge feature data with labels on TEAM_NAME + SEASON.
    Prints diagnostics for any unmatched rows.
    """
    df = df_features.merge(
        df_labels[["TEAM_NAME", "SEASON", "FINAL_SEED"]],
        on=["TEAM_NAME", "SEASON"],
        how="left",
    )

    # Check for unmatched rows
    unmatched = df[df["FINAL_SEED"].isna()]
    if len(unmatched) > 0:
        print(f"\nWARNING: {len(unmatched)} rows could not be matched to labels:")
        for _, row in unmatched.iterrows():
            print(f"  {row['SEASON']} - {row['TEAM_NAME']}")

        # Show what label names are available for those seasons
        problem_seasons = unmatched["SEASON"].unique()
        for szn in problem_seasons:
            label_names = sorted(df_labels[df_labels["SEASON"] == szn]["TEAM_NAME"].unique())
            feature_names = sorted(unmatched[unmatched["SEASON"] == szn]["TEAM_NAME"].unique())
            print(f"\n  Season {szn}:")
            print(f"    Unmatched feature names: {feature_names}")
            print(f"    Available label names:   {label_names}")
    else:
        print(f"\nAll {len(df)} rows matched successfully.")

    matched = df[df["FINAL_SEED"].notna()]
    print(f"Matched: {len(matched)} rows")
    print(f"Unmatched: {len(unmatched)} rows")
    print(f"\nFINAL_SEED distribution:")
    print(matched["FINAL_SEED"].describe())

    return df


if __name__ == "__main__":
    # Load feature data
    try:
        df_features = pd.read_csv(FEATURE_FILE)
        print(f"Loaded features: {FEATURE_FILE} ({len(df_features)} rows)")
    except FileNotFoundError:
        print(f"ERROR: Could not find {FEATURE_FILE}")
        print("Run the v4 scraper first to generate the feature data.")
        sys.exit(1)

    # Build labels
    df_labels = get_labels()
    print(f"Built labels for {len(df_labels)} team-seasons")

    # Check which seasons are in features vs labels
    feature_seasons = sorted(df_features["SEASON"].unique())
    label_seasons = sorted(df_labels["SEASON"].unique())
    print(f"\nSeasons in features: {feature_seasons}")
    print(f"Seasons in labels:   {label_seasons}")

    overlap = set(feature_seasons) & set(label_seasons)
    print(f"Overlapping seasons: {sorted(overlap)}")

    # Merge
    df_merged = merge_features_and_labels(df_features, df_labels)

    # Save
    df_merged.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved ML-ready dataset: {OUTPUT_FILE}")
    print(f"Shape: {df_merged.shape}")
    print(f"\nFirst few rows with target:")
    print(df_merged[["TEAM_NAME", "SEASON", "W_PCT", "FINAL_SEED"]].head(10).to_string(index=False))