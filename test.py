import pandas as pd
import requests
from io import StringIO

url = "https://www.basketball-reference.com/teams/ATL/2025_games.html"
headers = {"User-Agent": "Mozilla/5.0"}
response = requests.get(url, headers=headers, timeout=30)
tables = pd.read_html(StringIO(response.text))
df = tables[0]

print("Columns:", df.columns.tolist())
print()
print(df.head(10).to_string())