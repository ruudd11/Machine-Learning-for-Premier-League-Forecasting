"""
Collect formation data for EPL matches from multiple sources.

Sources:
  understat (recommended, free, no API key):
    - Scrapes formation data from understat.com
    - Has formation + player position data for all matches
    - No rate limits or API key needed

  football-data.org:
    - Free tier: match results, standings, scorers (no formations/lineups)
    - Paid tiers: includes lineups with formation data

  API-Football (api-sports.io):
    - Free tier: 100 requests/day, limited formation data on free plan
    - Paid tiers: full lineup/formation data

Usage:
  python collect_formations.py --source understat --seasons 2024 2025
  python collect_formations.py --source api-football --api-key YOUR_KEY --seasons 2024 2025
  python collect_formations.py --source football-data --api-key YOUR_KEY --seasons 2024 2025
"""

import argparse
import codecs
import csv
import json
import os
import re
import time
from datetime import datetime

import requests
import pandas as pd
from bs4 import BeautifulSoup


# --- Understat (free, no API key) ---

UNDERSTAT_BASE_URL = "https://understat.com"

# Understat uses the starting year of the season
SEASON_MAP_US = {
    "2223": 2022,
    "2324": 2023,
    "2425": 2024,
    "2526": 2025,
}


def get_understat_match_ids(season_year):
    """Get all match IDs and basic info for an EPL season from Understat."""
    url = f"{UNDERSTAT_BASE_URL}/league/EPL/{season_year}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    # Understat embeds match data in script tags as JSON
    soup = BeautifulSoup(resp.content, "html.parser")
    scripts = soup.find_all("script")

    for script in scripts:
        if script.string and "datesData" in script.string:
            # Extract the JSON string from: var datesData = JSON.parse('...')
            match = re.search(r"JSON\.parse\('(.+?)'\)", script.string)
            if match:
                json_str = match.group(1)
                # Decode unicode escape sequences
                json_str = codecs.decode(json_str, "unicode_escape")
                matches = json.loads(json_str)
                return matches

    return []


def get_understat_match_formations(match_id):
    """Get formation data for a specific match from Understat."""
    url = f"{UNDERSTAT_BASE_URL}/match/{match_id}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.content, "html.parser")
    scripts = soup.find_all("script")

    home_formation = ""
    away_formation = ""

    for script in scripts:
        if script.string and "rostersData" in script.string:
            match = re.search(r"JSON\.parse\('(.+?)'\)", script.string)
            if match:
                json_str = match.group(1)
                json_str = codecs.decode(json_str, "unicode_escape")
                rosters = json.loads(json_str)

                # Extract formations from roster data
                # Rosters has 'h' (home) and 'a' (away) keys
                if "h" in rosters and rosters["h"]:
                    # Get formation from the first player's team_title or from the roster structure
                    home_positions = {}
                    for player_id, player in rosters["h"].items():
                        pos = player.get("position", "")
                        if pos:
                            home_positions[pos] = home_positions.get(pos, 0) + 1

                if "a" in rosters and rosters["a"]:
                    away_positions = {}
                    for player_id, player in rosters["a"].items():
                        pos = player.get("position", "")
                        if pos:
                            away_positions[pos] = away_positions.get(pos, 0) + 1

        # Also check for shotsData which sometimes contains formation info
        if script.string and "match_info" in script.string:
            match_obj = re.search(r"JSON\.parse\('(.+?)'\)", script.string)
            if match_obj:
                json_str = match_obj.group(1)
                json_str = codecs.decode(json_str, "unicode_escape")
                try:
                    info = json.loads(json_str)
                    if isinstance(info, dict):
                        home_formation = info.get("h_formation", home_formation)
                        away_formation = info.get("a_formation", away_formation)
                except (json.JSONDecodeError, TypeError):
                    pass

    # If we didn't get formation from match_info, try to extract from the page
    if not home_formation or not away_formation:
        # Look for formation in the page text/elements
        formation_elements = soup.find_all("div", class_="lineup-formation")
        if len(formation_elements) >= 2:
            home_formation = home_formation or formation_elements[0].get_text(strip=True)
            away_formation = away_formation or formation_elements[1].get_text(strip=True)

    return home_formation, away_formation


def collect_formations_understat(seasons):
    """
    Collect formation data from Understat. Free, no API key needed.
    Scrapes each match page for formation info.
    """
    all_formations = []

    for season_label, season_year in SEASON_MAP_US.items():
        if season_label not in seasons and str(season_year) not in seasons:
            continue

        print(f"\n[Understat] Fetching matches for season {season_year} ({season_label})...")
        matches = get_understat_match_ids(season_year)

        # Filter to finished matches
        finished = [m for m in matches if m.get("isResult", False)]
        print(f"  Found {len(finished)} finished matches out of {len(matches)} total")

        for i, match in enumerate(finished):
            match_id = match["id"]
            match_date = match["datetime"][:10]
            home_team = match["h"]["title"]
            away_team = match["a"]["title"]
            home_goals = int(match["goals"]["h"])
            away_goals = int(match["goals"]["a"])

            # Fetch formation from match page
            formation_home = ""
            formation_away = ""
            try:
                formation_home, formation_away = get_understat_match_formations(match_id)
            except Exception as e:
                print(f"  [WARN] Could not fetch formations for match {match_id}: {e}")

            all_formations.append({
                "date": match_date,
                "home_team": home_team,
                "away_team": away_team,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "home_formation": formation_home,
                "away_formation": formation_away,
                "source": "understat",
                "match_id": match_id,
            })

            if (i + 1) % 20 == 0:
                print(f"  Processed {i + 1}/{len(finished)} matches")

            # Small delay to be respectful to the server
            time.sleep(0.3)

    return all_formations


# --- football-data.org ---

FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"
FOOTBALL_DATA_EPL_ID = 2021  # Premier League competition ID

# football-data.org uses calendar-year based season identifiers
# e.g. season 2024 = 2024/25 season
SEASON_MAP_FD = {
    "2223": 2022,
    "2324": 2023,
    "2425": 2024,
    "2526": 2025,
}


def get_football_data_matches(api_key, season_year):
    """
    Fetch all EPL matches for a season from football-data.org.
    season_year: integer, e.g. 2024 for the 2024/25 season
    """
    url = f"{FOOTBALL_DATA_BASE_URL}/competitions/{FOOTBALL_DATA_EPL_ID}/matches"
    headers = {"X-Auth-Token": api_key}
    params = {"season": season_year}

    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("matches", [])


def get_football_data_match_detail(api_key, match_id):
    """
    Fetch a single match detail (includes lineups on paid tiers).
    """
    url = f"{FOOTBALL_DATA_BASE_URL}/matches/{match_id}"
    headers = {"X-Auth-Token": api_key}

    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()


def collect_formations_football_data(api_key, seasons):
    """
    Collect formation data from football-data.org.
    NOTE: Formation/lineup data requires a paid tier.
    On the free tier, this will collect match metadata but formations may be empty.
    """
    all_formations = []

    for season_label, season_year in SEASON_MAP_FD.items():
        if season_label not in seasons and str(season_year) not in seasons:
            continue

        print(f"\n[football-data.org] Fetching matches for season {season_year} ({season_label})...")
        matches = get_football_data_matches(api_key, season_year)
        print(f"  Found {len(matches)} matches")

        for i, match in enumerate(matches):
            if match.get("status") != "FINISHED":
                continue

            match_date = match.get("utcDate", "")[:10]
            home_team = match["homeTeam"]["name"]
            away_team = match["awayTeam"]["name"]
            match_id = match["id"]

            # Try to get lineup/formation from match detail
            formation_home = ""
            formation_away = ""

            try:
                detail = get_football_data_match_detail(api_key, match_id)
                # On paid tiers, lineups contain formation info
                homeTeam_lineup = detail.get("homeTeam", {})
                awayTeam_lineup = detail.get("awayTeam", {})
                formation_home = homeTeam_lineup.get("formation", "")
                formation_away = awayTeam_lineup.get("formation", "")
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 403:
                    print(f"  [WARN] Match detail requires paid tier (match {match_id})")
                    # On free tier, skip individual match calls after first 403
                    break
                else:
                    print(f"  [ERROR] Failed to fetch match {match_id}: {e}")

            home_goals = match["score"]["fullTime"]["home"]
            away_goals = match["score"]["fullTime"]["away"]

            all_formations.append({
                "date": match_date,
                "home_team": home_team,
                "away_team": away_team,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "home_formation": formation_home,
                "away_formation": formation_away,
                "source": "football-data.org",
                "match_id": match_id,
            })

            # Rate limit: free tier = 10 requests/minute
            if (i + 1) % 9 == 0:
                print(f"  Processed {i + 1}/{len(matches)} matches, pausing for rate limit...")
                time.sleep(62)

    return all_formations


# --- API-Football (api-sports.io) ---

API_FOOTBALL_BASE_URL = "https://v3.football.api-sports.io"
API_FOOTBALL_EPL_ID = 39  # Premier League league ID

# API-Football uses the starting year of the season
SEASON_MAP_AF = {
    "2223": 2022,
    "2324": 2023,
    "2425": 2024,
    "2526": 2025,
}


def get_api_football_fixtures(api_key, season_year):
    """Fetch all EPL fixtures for a season from API-Football."""
    url = f"{API_FOOTBALL_BASE_URL}/fixtures"
    headers = {"x-apisports-key": api_key}
    params = {"league": API_FOOTBALL_EPL_ID, "season": season_year}

    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", [])


def get_api_football_lineups(api_key, fixture_id):
    """Fetch lineup/formation data for a specific fixture from API-Football."""
    url = f"{API_FOOTBALL_BASE_URL}/fixtures/lineups"
    headers = {"x-apisports-key": api_key}
    params = {"fixture": fixture_id}

    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", [])


def collect_formations_api_football(api_key, seasons):
    """
    Collect formation data from API-Football.
    Free tier: 100 requests/day — will fetch fixtures list + lineups.
    Supports resuming: loads existing data and skips already-collected fixtures.
    """
    all_formations = []
    request_count = 0

    # Load existing data to enable resuming
    existing_fixture_ids = set()
    output_path = "data/formation_data.csv"
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        # Only count fixtures that have formation data (not empty/NaN)
        has_formation = existing_df[existing_df["home_formation"].notna() & (existing_df["home_formation"] != "")]
        existing_fixture_ids = set(has_formation["fixture_id"].astype(int).tolist())
        # Keep existing good records
        for _, row in has_formation.iterrows():
            all_formations.append(row.to_dict())
        print(f"  Loaded {len(existing_fixture_ids)} fixtures with formation data from existing file")

    for season_label, season_year in SEASON_MAP_AF.items():
        if season_label not in seasons and str(season_year) not in seasons:
            continue

        print(f"\n[API-Football] Fetching fixtures for season {season_year} ({season_label})...")
        fixtures = get_api_football_fixtures(api_key, season_year)
        request_count += 1
        finished = [f for f in fixtures if f["fixture"]["status"]["short"] == "FT"]
        print(f"  Found {len(finished)} finished matches out of {len(fixtures)} total")

        # Filter out already collected fixtures
        remaining = [f for f in finished if f["fixture"]["id"] not in existing_fixture_ids]
        print(f"  {len(remaining)} matches still need formation data")

        for i, fixture in enumerate(remaining):
            fixture_id = fixture["fixture"]["id"]
            match_date = fixture["fixture"]["date"][:10]
            home_team = fixture["teams"]["home"]["name"]
            away_team = fixture["teams"]["away"]["name"]
            home_goals = fixture["goals"]["home"]
            away_goals = fixture["goals"]["away"]

            # Check remaining quota before each request
            if request_count >= 350:
                print(f"\n  [RATE LIMIT] Internal counter at {request_count}. Stopping as safety measure.")
                print(f"  {len(remaining) - i} matches remaining. Re-run to continue.")
                break

            # Fetch lineups for this fixture
            formation_home = ""
            formation_away = ""
            try:
                lineups = get_api_football_lineups(api_key, fixture_id)
                request_count += 1

                for lineup in lineups:
                    team_name = lineup["team"]["name"]
                    formation = lineup.get("formation", "")
                    if team_name == home_team:
                        formation_home = formation
                    else:
                        formation_away = formation

            except requests.exceptions.HTTPError as e:
                print(f"  [ERROR] Failed to fetch lineups for fixture {fixture_id}: {e}")

            # Only add if we actually got formation data
            if formation_home or formation_away:
                all_formations.append({
                    "date": match_date,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                    "home_formation": formation_home,
                    "away_formation": formation_away,
                    "source": "api-football",
                    "fixture_id": fixture_id,
                })

            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(remaining)} matches ({request_count} API requests used)")

            # Small delay to be respectful
            time.sleep(0.5)

    print(f"\n  Total API requests used this run: {request_count}")
    print(f"  Total formations collected: {len(all_formations)}")
    return all_formations


# --- Team name mapping ---
# Map API team names to your existing FBref team names
TEAM_NAME_MAP = {
    # football-data.org names -> FBref names
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "AFC Bournemouth": "Bournemouth",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion FC": "Brighton",
    "Chelsea FC": "Chelsea",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Ipswich Town FC": "Ipswich Town",
    "Leicester City FC": "Leicester City",
    "Liverpool FC": "Liverpool",
    "Manchester City FC": "Manchester City",
    "Manchester United FC": "Manchester United",
    "Newcastle United FC": "Newcastle Utd",
    "Nottingham Forest FC": "Nott'ham Forest",
    "Southampton FC": "Southampton",
    "Tottenham Hotspur FC": "Tottenham",
    "West Ham United FC": "West Ham",
    "Wolverhampton Wanderers FC": "Wolves",
    "Burnley FC": "Burnley",
    "Luton Town FC": "Luton Town",
    "Sheffield United FC": "Sheffield Utd",
    "Leeds United FC": "Leeds United",
    "Sunderland AFC": "Sunderland",
    # API-Football names
    "Manchester Utd": "Manchester United",
    "Nottingham": "Nott'ham Forest",
    "Nottingham Forest": "Nott'ham Forest",
    "Wolverhampton": "Wolves",
    "Newcastle": "Newcastle Utd",
    "Sheffield Utd": "Sheffield Utd",
    "Tottenham Hotspur": "Tottenham",
    "West Ham": "West Ham",
    "Ipswich": "Ipswich Town",
    "Leicester": "Leicester City",
    "Manchester United": "Manchester Utd",
    # Understat names -> FBref names
    "Manchester City": "Manchester City",
    "Manchester United": "Manchester United",
    "Newcastle United": "Newcastle Utd",
    "Nottingham Forest": "Nott'ham Forest",
    "Wolverhampton Wanderers": "Wolves",
    "Sheffield United": "Sheffield Utd",
    "Brighton and Hove Albion": "Brighton",
    "West Ham United": "West Ham",
    "Tottenham": "Tottenham",
    "Leeds": "Leeds United",
}


def normalize_team_name(name):
    """Map API team names to FBref-style names used in existing data."""
    return TEAM_NAME_MAP.get(name, name)


# --- Save & merge ---

def save_formations(formations, output_path):
    """Save formation data to CSV."""
    if not formations:
        print("No formation data to save.")
        return

    df = pd.DataFrame(formations)
    df["home_team"] = df["home_team"].apply(normalize_team_name)
    df["away_team"] = df["away_team"].apply(normalize_team_name)

    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} formation records to {output_path}")

    # Print formation distribution
    all_formations_list = (
        df["home_formation"].tolist() + df["away_formation"].tolist()
    )
    all_formations_list = [f for f in all_formations_list if f]
    if all_formations_list:
        formation_counts = pd.Series(all_formations_list).value_counts()
        print("\nFormation distribution:")
        print(formation_counts.to_string())

    return df


def merge_with_schedule(formations_df, schedule_path, output_path):
    """
    Merge formation data with existing schedule data.
    Joins on date + home_team to add home_formation and away_formation columns.
    """
    schedule_df = pd.read_csv(schedule_path)

    # Ensure date columns are comparable
    formations_df["date"] = pd.to_datetime(formations_df["date"]).dt.strftime("%Y-%m-%d")

    if "date" in schedule_df.columns:
        schedule_df["date"] = pd.to_datetime(schedule_df["date"]).dt.strftime("%Y-%m-%d")

    # Merge on date + home_team
    merge_cols = ["date", "home_team"]
    formation_subset = formations_df[["date", "home_team", "home_formation", "away_formation"]].copy()

    merged = schedule_df.merge(formation_subset, on=merge_cols, how="left")

    merged.to_csv(output_path, index=False)

    matched = merged["home_formation"].notna().sum()
    total = len(merged)
    print(f"\nMerged formations with schedule: {matched}/{total} matches have formation data")
    print(f"Saved to {output_path}")

    return merged


# --- Main ---

def main():
    parser = argparse.ArgumentParser(description="Collect EPL formation data from APIs")
    parser.add_argument(
        "--source",
        choices=["football-data", "api-football", "understat"],
        required=True,
        help="API source to use (understat is free, no key needed)",
    )
    parser.add_argument("--api-key", default=None, help="Your API key (not needed for understat)")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=["2425", "2526"],
        help="Seasons to collect (e.g. 2425 2526 or 2024 2025)",
    )
    parser.add_argument(
        "--output",
        default="data/formation_data.csv",
        help="Output CSV path (default: data/formation_data.csv)",
    )
    parser.add_argument(
        "--merge-with",
        default=None,
        help="Path to schedule CSV to merge formations into (e.g. data/epl_2025_schedule.csv)",
    )
    parser.add_argument(
        "--merge-output",
        default=None,
        help="Output path for merged data (default: adds _with_formations suffix)",
    )

    args = parser.parse_args()

    print(f"Source: {args.source}")
    print(f"Seasons: {args.seasons}")

    if args.source == "understat":
        formations = collect_formations_understat(args.seasons)
    elif args.source == "football-data":
        if not args.api_key:
            parser.error("--api-key is required for football-data source")
        formations = collect_formations_football_data(args.api_key, args.seasons)
    else:
        if not args.api_key:
            parser.error("--api-key is required for api-football source")
        formations = collect_formations_api_football(args.api_key, args.seasons)

    formations_df = save_formations(formations, args.output)

    if args.merge_with and formations_df is not None:
        merge_output = args.merge_output
        if not merge_output:
            base, ext = os.path.splitext(args.merge_with)
            merge_output = f"{base}_with_formations{ext}"
        merge_with_schedule(formations_df, args.merge_with, merge_output)


if __name__ == "__main__":
    main()
