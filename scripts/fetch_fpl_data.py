"""
Fetch FPL data from the official Fantasy Premier League API and save to JSON/CSV.
Calculates FPL points using the official scoring system.
"""
import requests
import json
import csv
import os

FPL_BASE = "https://fantasy.premierleague.com/api"

POSITION_MAP = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def fetch_bootstrap():
    """Fetch the main bootstrap-static endpoint."""
    url = f"{FPL_BASE}/bootstrap-static/"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_fixtures():
    """Fetch all fixtures for FDR data."""
    url = f"{FPL_BASE}/fixtures/"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def calc_fpl_points(p, pos):
    """
    Calculate estimated FPL points from cumulative stats using the official scoring.
    Note: This is an approximation — the actual FPL points include per-match
    appearance points and per-match clean sheet logic. We use season totals.
    """
    pts = 0
    mins = p.get("minutes", 0)
    starts = p.get("starts", 0)
    appearances = starts + max(0, (1 if mins > 0 and starts == 0 else 0))

    # Appearance points (estimate: 2 per start, 1 per sub appearance)
    # FPL gives 1pt for <60min, 2pt for >=60min per match
    # We approximate from total starts (likely 60+ min each)
    pts += starts * 2  # full appearances
    sub_apps = max(0, appearances - starts)
    pts += sub_apps * 1

    # Goals
    goals = p.get("goals_scored", 0)
    if pos == "GK":
        pts += goals * 10
    elif pos == "DEF":
        pts += goals * 6
    elif pos == "MID":
        pts += goals * 5
    elif pos == "FWD":
        pts += goals * 4

    # Assists
    pts += p.get("assists", 0) * 3

    # Clean sheets
    cs = p.get("clean_sheets", 0)
    if pos in ("GK", "DEF"):
        pts += cs * 4
    elif pos == "MID":
        pts += cs * 1

    # GK saves (1pt per 3 saves)
    if pos == "GK":
        pts += p.get("saves", 0) // 3

    # Penalty saves
    pts += p.get("penalties_saved", 0) * 5

    # Defensive contributions
    dc = p.get("defensive_contribution", 0)
    if pos == "DEF":
        pts += dc // 10 * 2
    elif pos in ("MID", "FWD"):
        pts += dc // 12 * 2

    # Penalty misses
    pts += p.get("penalties_missed", 0) * (-2)

    # Bonus
    pts += p.get("bonus", 0)

    # Goals conceded (GK/DEF: -1 per 2 goals conceded)
    if pos in ("GK", "DEF"):
        pts += (p.get("goals_conceded", 0) // 2) * (-1)

    # Yellow/Red cards
    pts += p.get("yellow_cards", 0) * (-1)
    pts += p.get("red_cards", 0) * (-3)

    # Own goals
    pts += p.get("own_goals", 0) * (-2)

    return pts


def get_upcoming_fdr(fixtures, team_id, current_event):
    """Get next 5 fixture difficulty ratings for a team."""
    upcoming = []
    for f in fixtures:
        if f.get("event") and f["event"] > current_event:
            if f["team_h"] == team_id:
                upcoming.append(f["team_h_difficulty"])
            elif f["team_a"] == team_id:
                upcoming.append(f["team_a_difficulty"])
        if len(upcoming) >= 5:
            break
    return upcoming


def process_data():
    """Fetch and process all FPL data."""
    print("Fetching FPL bootstrap data...")
    data = fetch_bootstrap()

    print("Fetching fixtures...")
    fixtures = fetch_fixtures()

    teams = {t["id"]: t for t in data["teams"]}
    current_event = data.get("current-event") or max(
        (e["id"] for e in data["events"] if e["finished"]), default=1
    )

    print(f"Current gameweek: {current_event}")
    print(f"Total players: {len(data['elements'])}")
    print(f"Total teams: {len(teams)}")

    players = []
    for p in data["elements"]:
        pos = POSITION_MAP.get(p["element_type"], "UNK")
        team = teams.get(p["team"], {})
        team_name = team.get("name", "Unknown")
        team_short = team.get("short_name", "UNK")

        # FDR for next 5 fixtures
        fdr_list = get_upcoming_fdr(fixtures, p["team"], current_event)
        fdr_avg = round(sum(fdr_list) / len(fdr_list), 2) if fdr_list else 0

        # Our calculated points vs FPL's actual total_points
        calc_pts = calc_fpl_points(p, pos)

        player = {
            "fpl_id": p["id"],
            "web_name": p["web_name"],
            "first_name": p["first_name"],
            "second_name": p["second_name"],
            "team_name": team_name,
            "team_short": team_short,
            "team_id": p["team"],
            "position": pos,
            "price": p["now_cost"] / 10,
            "total_points": p["total_points"],
            "calculated_points": calc_pts,
            "points_per_game": float(p.get("points_per_game", 0)),
            "form": float(p.get("form", 0)),
            "minutes": p.get("minutes", 0),
            "starts": p.get("starts", 0),
            "goals_scored": p.get("goals_scored", 0),
            "assists": p.get("assists", 0),
            "clean_sheets": p.get("clean_sheets", 0),
            "goals_conceded": p.get("goals_conceded", 0),
            "own_goals": p.get("own_goals", 0),
            "penalties_saved": p.get("penalties_saved", 0),
            "penalties_missed": p.get("penalties_missed", 0),
            "yellow_cards": p.get("yellow_cards", 0),
            "red_cards": p.get("red_cards", 0),
            "saves": p.get("saves", 0),
            "bonus": p.get("bonus", 0),
            "influence": float(p.get("influence", 0)),
            "creativity": float(p.get("creativity", 0)),
            "threat": float(p.get("threat", 0)),
            "ict_index": float(p.get("ict_index", 0)),
            "expected_goals": float(p.get("expected_goals", 0)),
            "expected_assists": float(p.get("expected_assists", 0)),
            "expected_goal_involvements": float(p.get("expected_goal_involvements", 0)),
            "expected_goals_conceded": float(p.get("expected_goals_conceded", 0)),
            "defensive_contribution": p.get("defensive_contribution", 0),
            "selected_by_percent": float(p.get("selected_by_percent", 0)),
            "transfers_in": p.get("transfers_in", 0),
            "transfers_out": p.get("transfers_out", 0),
            "chance_of_playing": p.get("chance_of_playing_next_round"),
            "news": p.get("news", ""),
            "fdr_next5": fdr_list,
            "fdr_avg": fdr_avg,
            "value_season": float(p.get("value_season", 0)),
            "value_form": float(p.get("value_form", 0)),
            # Per 90 stats
            "xg_per_90": float(p.get("expected_goals_per_90", 0)),
            "xa_per_90": float(p.get("expected_assists_per_90", 0)),
            "xgi_per_90": float(p.get("expected_goal_involvements_per_90", 0)),
            "goals_conceded_per_90": float(p.get("goals_conceded_per_90", 0)),
            "clean_sheets_per_90": float(p.get("clean_sheets_per_90", 0)),
            "saves_per_90": float(p.get("saves_per_90", 0)),
            "dc_per_90": float(p.get("defensive_contribution_per_90", 0)),
        }
        players.append(player)

    # Sort by total_points descending
    players.sort(key=lambda x: x["total_points"], reverse=True)

    return players, teams, current_event


def save_data(players, teams, current_event):
    """Save processed data to JSON and CSV."""
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)

    # JSON (full data)
    json_path = os.path.join(data_dir, "fpl_players.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "current_gameweek": current_event,
            "players": players,
            "teams": {str(k): v for k, v in teams.items()},
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(players)} players to {json_path}")

    # CSV (key fields for quick analysis)
    csv_path = os.path.join(data_dir, "fpl_players.csv")
    fields = [
        "fpl_id", "web_name", "team_short", "position", "price",
        "total_points", "calculated_points", "points_per_game", "form",
        "minutes", "starts", "goals_scored", "assists", "clean_sheets",
        "goals_conceded", "own_goals", "penalties_saved", "penalties_missed",
        "yellow_cards", "red_cards", "saves", "bonus",
        "expected_goals", "expected_assists", "expected_goal_involvements",
        "defensive_contribution", "selected_by_percent",
        "fdr_avg", "xg_per_90", "xa_per_90", "dc_per_90",
        "value_season", "value_form",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(players)
    print(f"Saved CSV to {csv_path}")


if __name__ == "__main__":
    players, teams, gw = process_data()
    save_data(players, teams, gw)

    # Print top 20
    print(f"\nTop 20 players by FPL points (GW {gw}):")
    print(f"{'Rank':>4} {'Name':<20} {'Team':<4} {'Pos':<4} {'£':>5} {'Pts':>4} {'Calc':>4} {'xG':>5} {'xA':>5} {'FDR':>4}")
    print("-" * 80)
    for i, p in enumerate(players[:20], 1):
        print(f"{i:>4} {p['web_name']:<20} {p['team_short']:<4} {p['position']:<4} "
              f"{p['price']:>5.1f} {p['total_points']:>4} {p['calculated_points']:>4} "
              f"{p['expected_goals']:>5.1f} {p['expected_assists']:>5.1f} {p['fdr_avg']:>4.1f}")
