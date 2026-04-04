"""
Update epl_all_schedule.csv with newer matches from football-data.co.uk
"""
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

def update_match_data():
    # Load existing data
    existing = pd.read_csv(DATA_DIR / "epl_all_schedule.csv")
    existing["date"] = pd.to_datetime(existing["date"])
    last_date = existing["date"].max()
    print(f"Existing data: {len(existing)} matches, last date: {last_date.strftime('%Y-%m-%d')}")

    # Load new data from football-data.co.uk
    new = pd.read_csv(DATA_DIR / "E0_2526_latest.csv")
    # Parse date (DD/MM/YYYY format)
    new["date_parsed"] = pd.to_datetime(new["Date"], format="%d/%m/%Y")
    new["time_str"] = new["Time"].fillna("15:00")
    new["date"] = pd.to_datetime(new["date_parsed"].dt.strftime("%Y-%m-%d") + " " + new["time_str"])

    # Filter to only new matches (after last existing date)
    new_matches = new[new["date_parsed"] > last_date].copy()
    print(f"New matches to add: {len(new_matches)} (from {new_matches['date_parsed'].min().strftime('%Y-%m-%d')} to {new_matches['date_parsed'].max().strftime('%Y-%m-%d')})")

    if len(new_matches) == 0:
        print("No new matches to add!")
        return

    # Map columns from football-data.co.uk format to our format
    # Our format: league,season,game,date,home_team,away_team,FTHG,FTAG,FTR,...
    rows = []
    for _, row in new_matches.iterrows():
        home = row["HomeTeam"]
        away = row["AwayTeam"]
        date_str = row["date"].strftime("%Y-%m-%d %H:%M:%S")
        game_str = f"{row['date_parsed'].strftime('%Y-%m-%d')} {home}-{away}"

        mapped = {
            "league": "ENG-Premier League",
            "season": "2526",
            "game": game_str,
            "date": date_str,
            "home_team": home,
            "away_team": away,
        }

        # Copy all stat columns that exist in both
        direct_cols = [
            "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
            "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC",
            "HY", "AY", "HR", "AR",
        ]
        for col in direct_cols:
            mapped[col] = row.get(col, "")

        # Referee
        mapped["referee"] = row.get("Referee", "")

        # Betting odds - copy all columns that exist in both formats
        for col in existing.columns:
            if col not in mapped and col in new.columns:
                mapped[col] = row.get(col, "")

        rows.append(mapped)

    new_df = pd.DataFrame(rows)

    # Ensure all columns from existing are present
    for col in existing.columns:
        if col not in new_df.columns:
            new_df[col] = ""

    # Reorder to match existing
    new_df = new_df[existing.columns]

    # Fix team name mismatches between data sources
    name_map = {
        "Nott'm Forest": "Nott'm Forest",
        "Man United": "Man United",
        "Man City": "Man City",
    }
    # Check for any team name differences
    existing_teams = set(existing["home_team"].unique())
    new_teams = set(new_df["home_team"].unique()) | set(new_df["away_team"].unique())
    missing = new_teams - existing_teams
    if missing:
        print(f"WARNING: New team names not in existing data: {missing}")
        print(f"Existing teams: {sorted(existing_teams)}")

    # Combine
    combined = pd.concat([existing, new_df], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values("date").reset_index(drop=True)

    # Save
    combined.to_csv(DATA_DIR / "epl_all_schedule.csv", index=False)
    print(f"Updated epl_all_schedule.csv: {len(combined)} matches (added {len(new_df)})")
    print(f"Date range: {combined['date'].min().strftime('%Y-%m-%d')} to {combined['date'].max().strftime('%Y-%m-%d')}")

    return combined


if __name__ == "__main__":
    update_match_data()
