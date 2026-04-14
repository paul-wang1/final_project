import pandas as pd

df = pd.read_csv("nba_combined_trade_deadline_features_2024-25.csv")
print(len(df))
print(df["TEAM_NAME"].nunique())