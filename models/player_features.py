"""
Player data feature engineering for match prediction.
Aggregates FBref player-level stats into team-level features per season.

Key features:
- Squad depth (total 90s played by top N players)
- Attack quality (team xG, xAG, goals per 90)
- Defense quality (tackles, interceptions, blocks)
- GK quality (save %, clean sheet %)
- Squad experience (avg age, minutes concentration)
- Key player dependency (top scorer share of team goals)
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")

# ── Team name mapping: FBref player data → football-data.co.uk match data ──
TEAM_NAME_MAP = {
    "Manchester City": "Man City",
    "Manchester Utd": "Man United",
    "Newcastle Utd": "Newcastle",
    "Nott'ham Forest": "Nott'm Forest",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    # These already match: Arsenal, Aston Villa, Bournemouth, Brentford,
    # Brighton, Chelsea, Crystal Palace, Everton, Fulham, Liverpool,
    # Southampton, Tottenham, West Ham, Wolves
}

# Season mapping: file prefix → match data season code
SEASON_MAP = {
    "2023": 2324,
    "2024": 2425,
    "2025": 2526,
}


def _load_player_csv(filepath):
    """Load FBref player CSV with sub-header handling."""
    df = pd.read_csv(filepath)
    # Row 0 contains actual stat names (sub-headers), data starts from row 1
    sub_headers = df.iloc[0].to_dict()
    data = df.iloc[1:].copy().reset_index(drop=True)
    # Map team names
    data["team"] = data["team"].map(lambda x: TEAM_NAME_MAP.get(x, x))
    return data, sub_headers


def _to_numeric(series):
    """Safely convert to numeric."""
    return pd.to_numeric(series, errors="coerce")


def _load_standard_stats(season_prefix):
    """Load and parse standard player stats."""
    filepath = DATA_DIR / f"epl_{season_prefix}_player_standard.csv"
    if not filepath.exists():
        return None
    data, _ = _load_player_csv(filepath)

    # Rename to meaningful names using known column positions
    col_map = {
        "Playing Time": "mp",
        "Playing Time.1": "starts",
        "Playing Time.2": "min",
        "Playing Time.3": "p90s",
        "Performance": "goals",
        "Performance.1": "assists",
        "Performance.2": "g_plus_a",
        "Performance.3": "goals_non_pk",
        "Performance.4": "pk",
        "Performance.5": "pk_att",
        "Performance.6": "yellow",
        "Performance.7": "red",
        "Expected": "xg",
        "Expected.1": "npxg",
        "Expected.2": "xag",
        "Expected.3": "npxg_plus_xag",
        "Progression": "prgc",
        "Progression.1": "prgp",
        "Progression.2": "prgr",
    }

    for old, new in col_map.items():
        if old in data.columns:
            data[new] = _to_numeric(data[old])

    return data


def _load_defense_stats(season_prefix):
    """Load defensive player stats."""
    filepath = DATA_DIR / f"epl_{season_prefix}_player_defense.csv"
    if not filepath.exists():
        return None
    data, _ = _load_player_csv(filepath)

    col_map = {
        "Tackles": "tkl",
        "Tackles.1": "tkl_won",
        "Tackles.2": "tkl_def3rd",
        "Tackles.3": "tkl_mid3rd",
        "Tackles.4": "tkl_att3rd",
        "Challenges.2": "tkl_pct",
        "Blocks": "blocks",
        "Blocks.1": "blocks_sh",
        "Blocks.2": "blocks_pass",
        "Int": "interceptions",
        "Tkl+Int": "tkl_plus_int",
        "Clr": "clearances",
        "Err": "errors",
    }

    data["p90s"] = _to_numeric(data["90s"])
    for old, new in col_map.items():
        if old in data.columns:
            data[new] = _to_numeric(data[old])

    return data


def _load_shooting_stats(season_prefix):
    """Load shooting player stats."""
    filepath = DATA_DIR / f"epl_{season_prefix}_player_shooting.csv"
    if not filepath.exists():
        return None
    data, _ = _load_player_csv(filepath)

    col_map = {
        "Standard": "sh_goals",
        "Standard.1": "shots",
        "Standard.2": "shots_on_target",
        "Standard.3": "sot_pct",
        "Standard.6": "goals_per_shot",
        "Standard.8": "avg_shot_dist",
        "Expected": "sh_xg",
        "Expected.1": "sh_npxg",
        "Expected.2": "npxg_per_shot",
        "Expected.3": "goals_minus_xg",
    }

    data["p90s"] = _to_numeric(data["90s"])
    for old, new in col_map.items():
        if old in data.columns:
            data[new] = _to_numeric(data[old])

    return data


def _load_gk_stats(season_prefix):
    """Load goalkeeper stats."""
    filepath = DATA_DIR / f"epl_{season_prefix}_player_goalkeeping.csv"
    if not filepath.exists():
        return None
    data, _ = _load_player_csv(filepath)

    col_map = {
        "Playing Time.3": "gk_90s",
        "Performance": "ga",
        "Performance.1": "ga90",
        "Performance.2": "sota",
        "Performance.3": "saves",
        "Performance.4": "save_pct",
        "Performance.5": "wins",
        "Performance.6": "draws",
        "Performance.7": "losses",
        "Performance.8": "cs",
        "Performance.9": "cs_pct",
    }

    for old, new in col_map.items():
        if old in data.columns:
            data[new] = _to_numeric(data[old])

    data["team"] = data["team"].map(lambda x: TEAM_NAME_MAP.get(x, x))
    return data


def aggregate_team_features(season_prefix):
    """
    Aggregate player stats into team-level features for one season.
    Returns dict: {team_name: {feature_name: value}}
    """
    std = _load_standard_stats(season_prefix)
    defense = _load_defense_stats(season_prefix)
    shooting = _load_shooting_stats(season_prefix)
    gk = _load_gk_stats(season_prefix)

    if std is None:
        return {}

    team_features = {}

    for team in std["team"].dropna().unique():
        feats = {}

        # ── Standard stats ──
        tp = std[std["team"] == team].copy()
        tp = tp[tp["p90s"].notna() & (tp["p90s"] > 0)]

        if len(tp) == 0:
            continue

        # Squad size & depth
        feats["squad_size"] = len(tp)
        feats["squad_total_90s"] = tp["p90s"].sum()
        feats["squad_avg_age"] = _to_numeric(tp["age"]).mean()

        # Minutes concentration (Herfindahl index on minutes)
        total_min = _to_numeric(tp["min"]).sum()
        if total_min > 0:
            min_shares = _to_numeric(tp["min"]) / total_min
            feats["minutes_herfindahl"] = (min_shares ** 2).sum()

        # Attack quality
        feats["team_goals"] = tp["goals"].sum()
        feats["team_assists"] = tp["assists"].sum()
        feats["team_xg"] = tp["xg"].sum()
        feats["team_npxg"] = tp["npxg"].sum()
        feats["team_xag"] = tp["xag"].sum()

        # Goals vs xG (overperformance)
        if feats["team_xg"] > 0:
            feats["goals_vs_xg"] = feats["team_goals"] - feats["team_xg"]

        # Key player dependency: top scorer's share of total goals
        if feats["team_goals"] > 0:
            feats["top_scorer_share"] = tp["goals"].max() / feats["team_goals"]
            top2 = tp.nlargest(2, "goals")["goals"].sum()
            feats["top2_scorer_share"] = top2 / feats["team_goals"]

        # Per-90 attack quality (weighted by 90s played)
        weights = tp["p90s"]
        total_w = weights.sum()
        if total_w > 0:
            feats["team_xg_per90"] = feats["team_xg"] / total_w * 11
            feats["team_xag_per90"] = feats["team_xag"] / total_w * 11

        # Progression
        feats["team_prgc"] = tp["prgc"].sum()
        feats["team_prgp"] = tp["prgp"].sum()
        feats["team_prgr"] = tp["prgr"].sum()

        # Cards
        feats["team_yellows"] = tp["yellow"].sum()
        feats["team_reds"] = tp["red"].sum()

        # ── Defense stats ──
        if defense is not None:
            td = defense[defense["team"] == team].copy()
            td = td[td["p90s"].notna() & (td["p90s"] > 0)]
            if len(td) > 0:
                feats["team_tackles"] = td["tkl"].sum()
                feats["team_tkl_won"] = td["tkl_won"].sum()
                feats["team_interceptions"] = td["interceptions"].sum()
                feats["team_blocks"] = td["blocks"].sum()
                feats["team_clearances"] = td["clearances"].sum()
                feats["team_errors"] = td["errors"].sum()
                feats["team_tkl_plus_int"] = td["tkl_plus_int"].sum()

                # Defensive per-90
                d_total_90 = td["p90s"].sum()
                if d_total_90 > 0:
                    feats["team_tkl_per90"] = feats["team_tackles"] / d_total_90 * 11
                    feats["team_int_per90"] = feats["team_interceptions"] / d_total_90 * 11

        # ── Shooting stats ──
        if shooting is not None:
            ts = shooting[shooting["team"] == team].copy()
            ts = ts[ts["p90s"].notna() & (ts["p90s"] > 0)]
            if len(ts) > 0:
                feats["team_shots"] = ts["shots"].sum()
                feats["team_sot"] = ts["shots_on_target"].sum()
                if feats["team_shots"] > 0:
                    feats["team_sot_pct"] = feats["team_sot"] / feats["team_shots"]
                feats["team_avg_shot_dist"] = ts["avg_shot_dist"].mean()
                feats["team_npxg_per_shot"] = ts["npxg_per_shot"].mean()
                feats["team_goals_minus_xg"] = ts["goals_minus_xg"].sum()

        # ── GK stats ──
        if gk is not None:
            tg = gk[gk["team"] == team].copy()
            # Get the #1 GK (most 90s)
            tg["gk_90s"] = _to_numeric(tg.get("gk_90s", pd.Series(dtype=float)))
            if len(tg) > 0 and tg["gk_90s"].notna().any():
                gk1 = tg.loc[tg["gk_90s"].idxmax()]
                feats["gk_save_pct"] = _to_numeric(pd.Series([gk1.get("save_pct")])).iloc[0]
                feats["gk_cs_pct"] = _to_numeric(pd.Series([gk1.get("cs_pct")])).iloc[0]
                feats["gk_ga90"] = _to_numeric(pd.Series([gk1.get("ga90")])).iloc[0]
                feats["gk_90s_played"] = gk1.get("gk_90s", np.nan)

        team_features[team] = feats

    return team_features


def add_player_features(df):
    """
    Add aggregated player-level features to match dataframe.

    IMPORTANT for data leakage: Player stats are SEASON-LEVEL aggregates.
    We use the PREVIOUS season's stats for all matches in the current season.
    This is safe because the previous season's data is fully known before
    the current season starts.

    For season 2223: no player data (no prior season file)
    For season 2324: use 2023 file (= 2223 season stats) — but file is labeled "2023" = "2324"
    Hmm, let me re-check the mapping.
    """
    # Season files: epl_2023_player_* = season 2324 stats
    #               epl_2024_player_* = season 2425 stats
    #               epl_2025_player_* = season 2526 stats
    #
    # For a match in season 2324: use previous season 2223 data → no file available
    # For a match in season 2425: use season 2324 data → file "2023"
    # For a match in season 2526: use season 2425 data → file "2024"
    #
    # So we can only add player features for seasons 2425 and 2526.
    # For 2324 matches, we could use same-season stats as a proxy (common in literature)
    # but that would be leakage. We use PRIOR season only.

    prior_season_map = {
        # match_season: player_file_prefix
        2425: "2023",  # 2324 season stats → file "2023"
        2526: "2024",  # 2425 season stats → file "2024"
    }

    df = df.copy()

    # Precompute all season aggregates
    all_team_features = {}
    for match_season, file_prefix in prior_season_map.items():
        all_team_features[match_season] = aggregate_team_features(file_prefix)

    # Get all player feature names
    all_feat_names = set()
    for season_data in all_team_features.values():
        for team_data in season_data.values():
            all_feat_names.update(team_data.keys())
    all_feat_names = sorted(all_feat_names)

    # Initialize columns
    for side in ["home", "away"]:
        for feat in all_feat_names:
            df[f"{side}_player_{feat}"] = np.nan

    # Fill in features
    for idx, row in df.iterrows():
        season = row["season"]
        if season not in all_team_features:
            continue

        season_data = all_team_features[season]
        for side, team_col in [("home", "home_team"), ("away", "away_team")]:
            team = row[team_col]
            if team in season_data:
                for feat, val in season_data[team].items():
                    df.loc[idx, f"{side}_player_{feat}"] = val

    # Compute diff features for key stats
    diff_feats = [
        "team_xg", "team_npxg", "team_xag", "team_goals",
        "team_xg_per90", "team_xag_per90",
        "team_tackles", "team_interceptions", "team_blocks",
        "team_tkl_per90", "team_int_per90",
        "team_shots", "team_sot", "team_sot_pct",
        "gk_save_pct", "gk_ga90",
        "squad_avg_age", "minutes_herfindahl",
        "top_scorer_share",
    ]

    for feat in diff_feats:
        hcol = f"home_player_{feat}"
        acol = f"away_player_{feat}"
        if hcol in df.columns and acol in df.columns:
            df[f"player_diff_{feat}"] = df[hcol] - df[acol]

    n_filled = df[[c for c in df.columns if c.startswith("home_player_")]].notna().any(axis=1).sum()
    print(f"  Player features added for {n_filled}/{len(df)} matches")
    print(f"  ({len(all_feat_names)} stats × 2 sides + {len(diff_feats)} diffs)")

    return df


def get_player_feature_columns(df):
    """Return list of player feature columns."""
    return [c for c in df.columns if c.startswith(("home_player_", "away_player_", "player_diff_"))
            and df[c].dtype in ["float64", "int64", "float32", "int32"]]


if __name__ == "__main__":
    from pipeline_builder import load_match_data, build_features

    print("Loading match data...")
    df = load_match_data()
    print(f"Total matches: {len(df)}")

    print("\nAggregating player features...")
    df = add_player_features(df)

    pcols = get_player_feature_columns(df)
    print(f"\nPlayer feature columns: {len(pcols)}")

    # Show coverage
    for season in df["season"].unique():
        sdf = df[df["season"] == season]
        has_data = sdf[[c for c in pcols if c.startswith("home_player_")]].notna().any(axis=1).sum()
        print(f"  Season {season}: {has_data}/{len(sdf)} matches have player features")

    # Show sample features for a team
    print("\nSample features (Arsenal, season 2526):")
    sample = df[(df["season"] == 2526) & (df["home_team"] == "Arsenal")].iloc[0]
    for col in sorted(pcols):
        if col.startswith("home_player_") and pd.notna(sample.get(col)):
            print(f"  {col}: {sample[col]:.2f}")
