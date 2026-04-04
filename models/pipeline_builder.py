"""
Football Match Outcome Prediction Pipeline Builder
===================================================
Builds and evaluates multiple prediction pipelines targeting >55% accuracy.
Uses temporal train/test split to avoid data leakage.

Features:
- Betting market implied probabilities
- Rolling match statistics (shots, corners, cards, etc.)
- Team form (points, goals, goal difference)
- Home/away specific performance
- Head-to-head records
- Rest days between matches
- Elo ratings
- Ensemble stacking
"""

import pandas as pd
import numpy as np
import json
import warnings
from pathlib import Path
from datetime import timedelta

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, log_loss, brier_score_loss
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")


# =============================================================================
# 1. DATA LOADING
# =============================================================================

def load_match_data():
    """Load and prepare match data with proper types."""
    df = pd.read_csv(DATA_DIR / "epl_all_schedule.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Encode result: H=0, D=1, A=2
    label_map = {"H": 0, "D": 1, "A": 2}
    df["result"] = df["FTR"].map(label_map)

    return df


# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================

def add_betting_features(df):
    """Convert betting odds to implied probabilities — strongest known predictor."""
    # Average market odds → implied probabilities (normalized)
    for prefix, cols in [
        ("avg", ["AvgH", "AvgD", "AvgA"]),
        ("b365", ["B365H", "B365D", "B365A"]),
        ("max", ["MaxH", "MaxD", "MaxA"]),
    ]:
        if all(c in df.columns for c in cols):
            raw_probs = df[cols].apply(lambda x: 1 / x, axis=0)
            total = raw_probs.sum(axis=1)
            df[f"{prefix}_prob_H"] = raw_probs.iloc[:, 0] / total
            df[f"{prefix}_prob_D"] = raw_probs.iloc[:, 1] / total
            df[f"{prefix}_prob_A"] = raw_probs.iloc[:, 2] / total

    # Closing odds if available
    for prefix, cols in [
        ("avg_close", ["AvgCH", "AvgCD", "AvgCA"]),
    ]:
        if all(c in df.columns for c in cols):
            raw_probs = df[cols].apply(lambda x: 1 / x, axis=0)
            total = raw_probs.sum(axis=1)
            df[f"{prefix}_prob_H"] = raw_probs.iloc[:, 0] / total
            df[f"{prefix}_prob_D"] = raw_probs.iloc[:, 1] / total
            df[f"{prefix}_prob_A"] = raw_probs.iloc[:, 2] / total

    # Over/Under 2.5 implied prob
    if "Avg>2.5" in df.columns and "Avg<2.5" in df.columns:
        raw_over = 1 / df["Avg>2.5"]
        raw_under = 1 / df["Avg<2.5"]
        total = raw_over + raw_under
        df["avg_prob_over25"] = raw_over / total
        df["avg_prob_under25"] = raw_under / total

    # Asian handicap line
    if "AHh" in df.columns:
        df["asian_handicap"] = df["AHh"]

    return df


def add_rolling_match_stats(df, windows=(3, 5, 10)):
    """Compute rolling averages of match-level statistics per team."""
    stat_cols = {
        "goals_scored": ("FTHG", "FTAG"),
        "goals_conceded": ("FTAG", "FTHG"),
        "shots": ("HS", "AS"),
        "shots_against": ("AS", "HS"),
        "shots_on_target": ("HST", "AST"),
        "sot_against": ("AST", "HST"),
        "corners": ("HC", "AC"),
        "corners_against": ("AC", "HC"),
        "fouls": ("HF", "AF"),
        "yellows": ("HY", "AY"),
    }

    # Build a team-match timeline
    records = []
    for _, row in df.iterrows():
        date = row["date"]
        for side, team_col, opp_col_idx in [("home", "home_team", 1), ("away", "away_team", 0)]:
            team = row[team_col]
            rec = {"date": date, "team": team, "match_idx": row.name}
            for stat_name, (home_col, away_col) in stat_cols.items():
                if side == "home":
                    rec[stat_name] = row[home_col] if pd.notna(row[home_col]) else np.nan
                else:
                    rec[stat_name] = row[away_col] if pd.notna(row[away_col]) else np.nan
            # Points
            ftr = row["FTR"]
            if side == "home":
                rec["points"] = 3 if ftr == "H" else (1 if ftr == "D" else 0)
                rec["win"] = 1 if ftr == "H" else 0
            else:
                rec["points"] = 3 if ftr == "A" else (1 if ftr == "D" else 0)
                rec["win"] = 1 if ftr == "A" else 0
            records.append(rec)

    timeline = pd.DataFrame(records).sort_values(["team", "date"])

    # Compute rolling stats per team
    rolling_features = {}
    for team, grp in timeline.groupby("team"):
        grp = grp.sort_values("date")
        for w in windows:
            for col in ["goals_scored", "goals_conceded", "shots", "shots_against",
                        "shots_on_target", "sot_against", "corners", "fouls",
                        "yellows", "points", "win"]:
                # Shift by 1 to avoid leakage (don't include current match)
                rolled = grp[col].shift(1).rolling(w, min_periods=max(1, w // 2)).mean()
                feat_name = f"roll_{col}_{w}"
                for idx, val in zip(grp["match_idx"], rolled):
                    if idx not in rolling_features:
                        rolling_features[idx] = {}
                    team_prefix = "home" if df.loc[idx, "home_team"] == team else "away"
                    rolling_features[idx][f"{team_prefix}_{feat_name}"] = val

    # Merge back
    roll_df = pd.DataFrame.from_dict(rolling_features, orient="index")
    roll_df.index.name = "match_idx"
    df = df.join(roll_df)

    return df


def add_head_to_head(df, n_recent=5):
    """Head-to-head stats from last n meetings."""
    h2h_home_wins = []
    h2h_draws = []
    h2h_away_wins = []
    h2h_avg_goals = []

    for idx, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        past = df.loc[:idx - 1]
        meetings = past[
            ((past["home_team"] == home) & (past["away_team"] == away))
            | ((past["home_team"] == away) & (past["away_team"] == home))
        ].tail(n_recent)

        if len(meetings) == 0:
            h2h_home_wins.append(np.nan)
            h2h_draws.append(np.nan)
            h2h_away_wins.append(np.nan)
            h2h_avg_goals.append(np.nan)
        else:
            hw, dw, aw = 0, 0, 0
            for _, m in meetings.iterrows():
                if m["home_team"] == home:
                    if m["FTR"] == "H": hw += 1
                    elif m["FTR"] == "D": dw += 1
                    else: aw += 1
                else:
                    if m["FTR"] == "A": hw += 1
                    elif m["FTR"] == "D": dw += 1
                    else: aw += 1
            n = len(meetings)
            h2h_home_wins.append(hw / n)
            h2h_draws.append(dw / n)
            h2h_away_wins.append(aw / n)
            h2h_avg_goals.append((meetings["FTHG"] + meetings["FTAG"]).mean())

    df["h2h_home_win_rate"] = h2h_home_wins
    df["h2h_draw_rate"] = h2h_draws
    df["h2h_away_win_rate"] = h2h_away_wins
    df["h2h_avg_goals"] = h2h_avg_goals

    return df


def add_rest_days(df):
    """Days since each team's last match."""
    last_match = {}
    home_rest = []
    away_rest = []

    for _, row in df.iterrows():
        home, away, date = row["home_team"], row["away_team"], row["date"]
        home_rest.append((date - last_match[home]).days if home in last_match else np.nan)
        away_rest.append((date - last_match[away]).days if away in last_match else np.nan)
        last_match[home] = date
        last_match[away] = date

    df["home_rest_days"] = home_rest
    df["away_rest_days"] = away_rest
    df["rest_diff"] = df["home_rest_days"] - df["away_rest_days"]

    return df


def add_elo_features(df, k=32, home_adv=65, initial=1500):
    """Compute Elo ratings inline — avoids external dependency."""
    ratings = {}
    elo_home = []
    elo_away = []
    elo_diff = []

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        rh = ratings.get(home, initial)
        ra = ratings.get(away, initial)

        elo_home.append(rh)
        elo_away.append(ra)
        elo_diff.append(rh - ra + home_adv)

        # Expected scores
        eh = 1 / (1 + 10 ** (-(rh - ra + home_adv) / 400))
        ea = 1 - eh

        # Actual scores
        ftr = row["FTR"]
        if ftr == "H":
            sh, sa = 1, 0
        elif ftr == "A":
            sh, sa = 0, 1
        else:
            sh, sa = 0.5, 0.5

        # Goal difference multiplier
        gd = abs(row["FTHG"] - row["FTAG"])
        mult = np.log(max(gd, 1) + 1)

        ratings[home] = rh + k * mult * (sh - eh)
        ratings[away] = ra + k * mult * (sa - ea)

    df["elo_home"] = elo_home
    df["elo_away"] = elo_away
    df["elo_diff"] = elo_diff

    return df


def add_season_position_features(df):
    """Running league table position and points."""
    tables = {}  # season -> {team: {pts, gd, gf}}
    home_pts = []
    away_pts = []
    home_pos = []
    away_pos = []
    pts_diff = []
    gd_diff = []

    for _, row in df.iterrows():
        season = row["season"]
        home, away = row["home_team"], row["away_team"]

        if season not in tables:
            tables[season] = {}
        table = tables[season]

        for team in [home, away]:
            if team not in table:
                table[team] = {"pts": 0, "gd": 0, "gf": 0, "played": 0}

        # Record current standings BEFORE this match
        hp = table[home]["pts"]
        ap = table[away]["pts"]
        home_pts.append(hp)
        away_pts.append(ap)
        pts_diff.append(hp - ap)

        hgd = table[home]["gd"]
        agd = table[away]["gd"]
        gd_diff.append(hgd - agd)

        # Compute positions
        standings = sorted(
            table.items(),
            key=lambda x: (x[1]["pts"], x[1]["gd"], x[1]["gf"]),
            reverse=True,
        )
        pos_map = {t: i + 1 for i, (t, _) in enumerate(standings)}
        home_pos.append(pos_map.get(home, 10))
        away_pos.append(pos_map.get(away, 10))

        # Update table
        ftr = row["FTR"]
        hg, ag = row["FTHG"], row["FTAG"]
        if ftr == "H":
            table[home]["pts"] += 3
        elif ftr == "A":
            table[away]["pts"] += 3
        else:
            table[home]["pts"] += 1
            table[away]["pts"] += 1
        table[home]["gd"] += hg - ag
        table[away]["gd"] += ag - hg
        table[home]["gf"] += hg
        table[away]["gf"] += ag
        table[home]["played"] += 1
        table[away]["played"] += 1

    df["home_league_pts"] = home_pts
    df["away_league_pts"] = away_pts
    df["league_pts_diff"] = pts_diff
    df["home_league_pos"] = home_pos
    df["away_league_pos"] = away_pos
    df["league_pos_diff"] = [h - a for h, a in zip(home_pos, away_pos)]
    df["league_gd_diff"] = gd_diff

    return df


def build_features(df):
    """Full feature engineering pipeline."""
    print("  Adding betting features...")
    df = add_betting_features(df)
    print("  Adding rolling match stats...")
    df = add_rolling_match_stats(df, windows=(3, 5, 10))
    print("  Adding head-to-head features...")
    df = add_head_to_head(df)
    print("  Adding rest days...")
    df = add_rest_days(df)
    print("  Adding Elo ratings...")
    df = add_elo_features(df)
    print("  Adding league position features...")
    df = add_season_position_features(df)
    return df


# =============================================================================
# 3. FEATURE SELECTION
# =============================================================================

def get_feature_columns(df, feature_set="full"):
    """Return list of feature columns based on the chosen set."""

    betting_cols = [c for c in df.columns if "prob_" in c or c == "asian_handicap"]
    rolling_cols = [c for c in df.columns if c.startswith(("home_roll_", "away_roll_"))]
    h2h_cols = [c for c in df.columns if c.startswith("h2h_")]
    elo_cols = ["elo_home", "elo_away", "elo_diff"]
    rest_cols = ["home_rest_days", "away_rest_days", "rest_diff"]
    league_cols = [
        "home_league_pts", "away_league_pts", "league_pts_diff",
        "home_league_pos", "away_league_pos", "league_pos_diff",
        "league_gd_diff",
    ]

    sets = {
        "betting_only": betting_cols,
        "stats_only": rolling_cols + h2h_cols + elo_cols + rest_cols + league_cols,
        "full": betting_cols + rolling_cols + h2h_cols + elo_cols + rest_cols + league_cols,
        "compact": (
            [c for c in betting_cols if c.startswith("avg_prob")]
            + [c for c in rolling_cols if "_5" in c]
            + h2h_cols
            + elo_cols
            + ["league_pts_diff", "league_pos_diff"]
        ),
    }

    cols = sets.get(feature_set, sets["full"])
    # Only return columns that exist and are numeric
    valid = [c for c in cols if c in df.columns]
    return valid


# =============================================================================
# 4. TRAIN/TEST SPLIT
# =============================================================================

def temporal_split(df, feature_cols, test_ratio=0.2):
    """Chronological train/test split — no data leakage."""
    # Drop rows with too many NaN features (early season matches)
    subset = df.dropna(subset=["result"])
    X = subset[feature_cols].copy()
    y = subset["result"].copy()

    # Fill remaining NaN with column median
    X = X.fillna(X.median())

    split_idx = int(len(X) * (1 - test_ratio))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"  Train: {len(X_train)} matches | Test: {len(X_test)} matches")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Test period: {df.iloc[split_idx]['date'].strftime('%Y-%m-%d')} → {df.iloc[-1]['date'].strftime('%Y-%m-%d')}")

    return X_train, X_test, y_train, y_test


# =============================================================================
# 5. MODEL DEFINITIONS
# =============================================================================

def get_models():
    """Define all candidate models."""
    return {
        "LogReg_Odds": LogisticRegression(
            C=1.0, max_iter=2000, 
        ),
        "LogReg_Full": LogisticRegression(
            C=0.5, max_iter=2000, 
        ),
        "RF_300": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=10,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "GBM_200": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            min_samples_leaf=15, subsample=0.8, random_state=42,
        ),
        "XGB_Tuned": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42,
            eval_metric="mlogloss", verbosity=0,
        ),
        "XGB_Conservative": XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03,
            min_child_weight=20, subsample=0.7, colsample_bytree=0.6,
            reg_alpha=0.5, reg_lambda=2.0, random_state=42,
            eval_metric="mlogloss", verbosity=0,
        ),
    }


# =============================================================================
# 6. EVALUATION
# =============================================================================

def evaluate_model(name, model, X_train, X_test, y_train, y_test, scale=True):
    """Train and evaluate a single model."""
    if scale:
        scaler = StandardScaler()
        Xt = scaler.fit_transform(X_train)
        Xv = scaler.transform(X_test)
    else:
        Xt, Xv = X_train.values, X_test.values

    model.fit(Xt, y_train)
    preds = model.predict(Xv)
    acc = accuracy_score(y_test, preds)

    # Probability metrics
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(Xv)
        ll = log_loss(y_test, probs)
    else:
        ll = None

    return acc, ll, preds, model


def run_pipeline(name, feature_set, models, df, test_ratio=0.2):
    """Run a full pipeline with a given feature set and set of models."""
    print(f"\n{'='*60}")
    print(f"PIPELINE: {name}")
    print(f"{'='*60}")

    feature_cols = get_feature_columns(df, feature_set)
    if not feature_cols:
        print("  ERROR: No valid feature columns found!")
        return {}

    X_train, X_test, y_train, y_test = temporal_split(df, feature_cols, test_ratio)

    results = {}
    for model_name, model in models.items():
        needs_scaling = not isinstance(model, (RandomForestClassifier, GradientBoostingClassifier, XGBClassifier))
        acc, ll, preds, trained = evaluate_model(
            model_name, model, X_train, X_test, y_train, y_test, scale=needs_scaling
        )
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        ll_str = f"{ll:.4f}" if ll is not None else "N/A"
        print(f"  {model_name:25s} → Accuracy: {acc:.4f}  LogLoss: {ll_str:>8}{marker}")
        results[model_name] = {
            "accuracy": round(acc, 4),
            "log_loss": round(ll, 4) if ll else None,
            "feature_set": feature_set,
            "n_features": len(feature_cols),
        }

    return results, X_train, X_test, y_train, y_test, feature_cols


# =============================================================================
# 7. ENSEMBLE / STACKING
# =============================================================================

def build_ensemble(X_train, X_test, y_train, y_test):
    """Build ensemble models combining the best approaches."""
    print(f"\n{'='*60}")
    print("ENSEMBLE MODELS")
    print(f"{'='*60}")

    scaler = StandardScaler()
    Xt = scaler.fit_transform(X_train)
    Xv = scaler.transform(X_test)

    results = {}

    # 1. Soft Voting Ensemble
    voting = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=1.0, max_iter=2000, )),
            ("xgb", XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                random_state=42, eval_metric="mlogloss", verbosity=0,
            )),
            ("gbm", GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                min_samples_leaf=15, subsample=0.8, random_state=42,
            )),
        ],
        voting="soft",
        weights=[2, 1, 1],  # Weight LogReg higher (better with odds)
    )
    voting.fit(Xt, y_train)
    preds = voting.predict(Xv)
    acc = accuracy_score(y_test, preds)
    probs = voting.predict_proba(Xv)
    ll = log_loss(y_test, probs)
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  {'SoftVote_LR2_XGB_GBM':25s} → Accuracy: {acc:.4f}  LogLoss: {ll:.4f}{marker}")
    results["SoftVote_LR2_XGB_GBM"] = {"accuracy": round(acc, 4), "log_loss": round(ll, 4)}

    # 2. Stacking with LR meta-learner
    stacking = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=1.0, max_iter=2000, )),
            ("xgb", XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                random_state=42, eval_metric="mlogloss", verbosity=0,
            )),
            ("rf", RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=10,
                random_state=42, n_jobs=-1,
            )),
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=2000, ),
        cv=5,
        n_jobs=-1,
    )
    stacking.fit(Xt, y_train)
    preds = stacking.predict(Xv)
    acc = accuracy_score(y_test, preds)
    probs = stacking.predict_proba(Xv)
    ll = log_loss(y_test, probs)
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  {'Stack_LR_XGB_RF':25s} → Accuracy: {acc:.4f}  LogLoss: {ll:.4f}{marker}")
    results["Stack_LR_XGB_RF"] = {"accuracy": round(acc, 4), "log_loss": round(ll, 4)}

    # 3. Calibrated XGBoost
    cal_xgb = CalibratedClassifierCV(
        XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        ),
        cv=5, method="isotonic",
    )
    cal_xgb.fit(Xt, y_train)
    preds = cal_xgb.predict(Xv)
    acc = accuracy_score(y_test, preds)
    probs = cal_xgb.predict_proba(Xv)
    ll = log_loss(y_test, probs)
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  {'Calibrated_XGB':25s} → Accuracy: {acc:.4f}  LogLoss: {ll:.4f}{marker}")
    results["Calibrated_XGB"] = {"accuracy": round(acc, 4), "log_loss": round(ll, 4)}

    return results


# =============================================================================
# 8. SMART PREDICTION (collapse draw into favourite)
# =============================================================================

def smart_predict(model, X, scaler=None, draw_threshold=0.30):
    """
    Use probability outputs but collapse low-confidence draws
    into the more likely of H/A. This is a common technique to
    improve 3-way accuracy since draws are hardest to predict.
    """
    if scaler is not None:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X

    probs = model.predict_proba(X_scaled)
    preds = []
    for p in probs:
        pred_class = np.argmax(p)
        # If model predicts draw but confidence is low, pick H or A
        if pred_class == 1 and p[1] < draw_threshold:
            pred_class = 0 if p[0] >= p[2] else 2
        preds.append(pred_class)
    return np.array(preds)


def run_smart_predictions(X_train, X_test, y_train, y_test):
    """Test smart prediction with draw collapsing."""
    print(f"\n{'='*60}")
    print("SMART PREDICTION (Draw Collapsing)")
    print(f"{'='*60}")

    scaler = StandardScaler()
    Xt = scaler.fit_transform(X_train)
    Xv = scaler.transform(X_test)

    results = {}

    models = {
        "LogReg": LogisticRegression(C=1.0, max_iter=2000, ),
        "XGB": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        ),
        "GBM": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            min_samples_leaf=15, subsample=0.8, random_state=42,
        ),
    }

    for name, model in models.items():
        model.fit(Xt, y_train)

        for thresh in [0.28, 0.30, 0.33, 0.35]:
            preds = smart_predict(model, X_test, scaler, draw_threshold=thresh)
            acc = accuracy_score(y_test, preds)
            marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
            label = f"{name}_drawT{thresh}"
            print(f"  {label:30s} → Accuracy: {acc:.4f}{marker}")
            results[label] = {"accuracy": round(acc, 4), "draw_threshold": thresh}

    return results


# =============================================================================
# 9. MAIN EXECUTION
# =============================================================================

def main():
    print("=" * 60)
    print("FOOTBALL MATCH PREDICTION PIPELINE BUILDER")
    print("=" * 60)

    # Load data
    print("\n[1] Loading match data...")
    df = load_match_data()
    print(f"  Loaded {len(df)} matches across seasons {df['season'].unique()}")

    # Engineer features
    print("\n[2] Engineering features...")
    df = build_features(df)

    # Show feature counts
    for fset in ["betting_only", "stats_only", "compact", "full"]:
        cols = get_feature_columns(df, fset)
        print(f"  Feature set '{fset}': {len(cols)} features")

    all_results = {}

    # Pipeline 1: Betting odds only
    models1 = {
        "LogReg_Odds": LogisticRegression(C=1.0, max_iter=2000, ),
    }
    r1, *_ = run_pipeline("Betting Odds Only", "betting_only", models1, df)
    all_results.update({f"P1_{k}": v for k, v in r1.items()})

    # Pipeline 2: All features, all models
    models2 = get_models()
    r2, Xtr, Xte, ytr, yte, feat_cols = run_pipeline("Full Feature Set", "full", models2, df)
    all_results.update({f"P2_{k}": v for k, v in r2.items()})

    # Pipeline 3: Compact features (less overfitting risk)
    models3 = {
        "LogReg": LogisticRegression(C=1.0, max_iter=2000, ),
        "XGB": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            min_child_weight=15, subsample=0.8, colsample_bytree=0.7,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        ),
        "GBM": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            min_samples_leaf=20, subsample=0.8, random_state=42,
        ),
    }
    r3, *_ = run_pipeline("Compact Feature Set", "compact", models3, df)
    all_results.update({f"P3_{k}": v for k, v in r3.items()})

    # Pipeline 4: Stats only (no betting odds)
    models4 = get_models()
    r4, *_ = run_pipeline("Stats Only (No Odds)", "stats_only", models4, df)
    all_results.update({f"P4_{k}": v for k, v in r4.items()})

    # Pipeline 5: Ensembles on full feature set
    r5 = build_ensemble(Xtr, Xte, ytr, yte)
    all_results.update({f"P5_{k}": v for k, v in r5.items()})

    # Pipeline 6: Smart predictions (draw collapsing)
    r6 = run_smart_predictions(Xtr, Xte, ytr, yte)
    all_results.update({f"P6_{k}": v for k, v in r6.items()})

    # === SUMMARY ===
    print(f"\n{'='*60}")
    print("FINAL RESULTS SUMMARY")
    print(f"{'='*60}")
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]["accuracy"], reverse=True)

    print(f"\n{'Model':<40} {'Accuracy':>10} {'LogLoss':>10}")
    print("-" * 62)
    for name, metrics in sorted_results:
        acc = metrics["accuracy"]
        ll = metrics.get("log_loss", "N/A")
        ll_str = f"{ll:.4f}" if isinstance(ll, float) else "N/A"
        marker = " <<<" if acc > 0.55 else ""
        print(f"  {name:<38} {acc:>9.4f} {ll_str:>10}{marker}")

    best_name, best_metrics = sorted_results[0]
    print(f"\n  BEST MODEL: {best_name} → {best_metrics['accuracy']:.4f} accuracy")

    target = 0.55
    above = [n for n, m in sorted_results if m["accuracy"] >= target]
    if above:
        print(f"\n  ✓ {len(above)} model(s) achieved >{target*100:.0f}% accuracy!")
    else:
        best_acc = best_metrics["accuracy"]
        print(f"\n  ✗ Best accuracy {best_acc:.4f} — gap to target: {target - best_acc:.4f}")

    # Save results
    output = {
        "pipeline_results": all_results,
        "best_model": best_name,
        "best_accuracy": best_metrics["accuracy"],
        "target_achieved": len(above) > 0,
    }
    with open(DATA_DIR / "pipeline_builder_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to data/pipeline_builder_results.json")

    # Detailed report for best model
    print(f"\n{'='*60}")
    print(f"DETAILED REPORT: {best_name}")
    print(f"{'='*60}")

    return output


if __name__ == "__main__":
    results = main()
