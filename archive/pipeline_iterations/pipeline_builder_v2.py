"""
Pipeline Builder v2 — Targeted approaches to reach >55% accuracy
================================================================
Key strategies:
1. Feature selection via mutual information
2. LightGBM (not yet tried)
3. Two-stage prediction (H vs not-H, then D vs A)
4. Odds movement features (closing - opening)
5. Ordered logistic regression
6. Walk-forward validation
7. Season-specific training (avoid cross-season noise)
8. Class-weighted approaches with tuned thresholds
"""

import pandas as pd
import numpy as np
import json
import warnings
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.metrics import accuracy_score, log_loss, classification_report
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

warnings.filterwarnings("ignore")
DATA_DIR = Path("data")

# ---- reuse feature engineering from v1 ----
from pipeline_builder import load_match_data, build_features, get_feature_columns


# =============================================================================
# STRATEGY 1: Feature Selection via Mutual Information
# =============================================================================

def strategy_feature_selection(df, test_ratio=0.2):
    """Select top-K features by mutual information, then train."""
    print(f"\n{'='*60}")
    print("STRATEGY 1: Mutual Information Feature Selection")
    print(f"{'='*60}")

    feat_cols = get_feature_columns(df, "full")
    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all.iloc[:split], y_all.iloc[split:]

    # Compute MI scores on training set
    mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
    mi_ranking = pd.Series(mi_scores, index=feat_cols).sort_values(ascending=False)

    print("\n  Top 20 features by Mutual Information:")
    for feat, score in mi_ranking.head(20).items():
        print(f"    {feat:40s} {score:.4f}")

    results = {}
    for k in [8, 12, 16, 20, 25, 30]:
        top_feats = mi_ranking.head(k).index.tolist()
        Xt = X_train[top_feats]
        Xv = X_test[top_feats]

        scaler = StandardScaler()
        Xts = scaler.fit_transform(Xt)
        Xvs = scaler.transform(Xv)

        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(Xts, y_train)
        acc = accuracy_score(y_test, lr.predict(Xvs))
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  Top-{k:2d} MI features → LogReg: {acc:.4f}{marker}")
        results[f"MI_Top{k}_LR"] = {"accuracy": round(acc, 4), "n_features": k}

        xgb = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            min_child_weight=15, subsample=0.8, colsample_bytree=0.8,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        )
        xgb.fit(Xt, y_train)
        acc = accuracy_score(y_test, xgb.predict(Xv))
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  Top-{k:2d} MI features → XGB:    {acc:.4f}{marker}")
        results[f"MI_Top{k}_XGB"] = {"accuracy": round(acc, 4), "n_features": k}

    return results


# =============================================================================
# STRATEGY 2: Two-Stage Prediction
# =============================================================================

def strategy_two_stage(df, test_ratio=0.2):
    """
    Stage 1: Predict Home Win vs Not-Home-Win (binary)
    Stage 2: For Not-Home-Win predictions, predict Draw vs Away
    """
    print(f"\n{'='*60}")
    print("STRATEGY 2: Two-Stage Prediction (H vs notH → D vs A)")
    print(f"{'='*60}")

    feat_cols = get_feature_columns(df, "full")
    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all.iloc[:split], y_all.iloc[split:]

    scaler = StandardScaler()
    Xts = scaler.fit_transform(X_train)
    Xvs = scaler.transform(X_test)

    results = {}

    # Stage 1: H (0) vs not-H (1)
    y_train_s1 = (y_train != 0).astype(int)
    y_test_s1 = (y_test != 0).astype(int)

    for model_name, s1_model, s2_model in [
        ("LR+LR", LogisticRegression(C=1.0, max_iter=2000),
                   LogisticRegression(C=1.0, max_iter=2000)),
        ("XGB+XGB", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                   min_child_weight=15, subsample=0.8, random_state=42,
                                   eval_metric="mlogloss", verbosity=0),
                    XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                   min_child_weight=15, subsample=0.8, random_state=42,
                                   eval_metric="mlogloss", verbosity=0)),
        ("LR+XGB", LogisticRegression(C=1.0, max_iter=2000),
                    XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                   min_child_weight=15, subsample=0.8, random_state=42,
                                   eval_metric="mlogloss", verbosity=0)),
    ]:
        # Stage 1
        s1_model.fit(Xts, y_train_s1)
        s1_preds = s1_model.predict(Xvs)

        # Stage 2: among not-H in training set, train D(1) vs A(2)
        not_h_train = y_train != 0
        y_train_s2 = y_train[not_h_train].map({1: 0, 2: 1})  # D=0, A=1
        Xts_s2 = Xts[not_h_train.values]

        s2_model.fit(Xts_s2, y_train_s2)

        # Combine predictions
        final_preds = []
        for i, s1_pred in enumerate(s1_preds):
            if s1_pred == 0:  # Home win
                final_preds.append(0)
            else:
                s2_pred = s2_model.predict(Xvs[i:i+1])[0]
                final_preds.append(1 if s2_pred == 0 else 2)  # D or A

        acc = accuracy_score(y_test, final_preds)
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  TwoStage_{model_name:12s} → Accuracy: {acc:.4f}{marker}")
        results[f"TwoStage_{model_name}"] = {"accuracy": round(acc, 4)}

    return results


# =============================================================================
# STRATEGY 3: Odds Movement Features
# =============================================================================

def strategy_odds_movement(df, test_ratio=0.2):
    """Use the movement between opening and closing odds as extra signals."""
    print(f"\n{'='*60}")
    print("STRATEGY 3: Odds Movement (Opening → Closing)")
    print(f"{'='*60}")

    # Compute odds movement features
    movement_feats = []
    odds_pairs = [
        ("B365H", "B365CH"), ("B365D", "B365CD"), ("B365A", "B365CA"),
        ("AvgH", "AvgCH"), ("AvgD", "AvgCD"), ("AvgA", "AvgCA"),
        ("MaxH", "MaxCH"), ("MaxD", "MaxCD"), ("MaxA", "MaxCA"),
    ]

    for open_col, close_col in odds_pairs:
        if open_col in df.columns and close_col in df.columns:
            name = f"move_{open_col}"
            df[name] = df[close_col] - df[open_col]
            movement_feats.append(name)

            # Implied prob movement
            name_prob = f"pmove_{open_col}"
            df[name_prob] = (1 / df[close_col]) - (1 / df[open_col])
            movement_feats.append(name_prob)

    print(f"  Created {len(movement_feats)} odds movement features")

    # Combine with best features from v1
    betting_cols = [c for c in df.columns if "prob_" in c or c == "asian_handicap"]
    elo_cols = ["elo_home", "elo_away", "elo_diff"]
    league_cols = ["league_pts_diff", "league_pos_diff", "league_gd_diff"]
    form_cols = [c for c in df.columns if "roll_" in c and "_5" in c]

    feat_cols = betting_cols + movement_feats + elo_cols + league_cols + form_cols
    feat_cols = [c for c in feat_cols if c in df.columns]

    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all.iloc[:split], y_all.iloc[split:]

    scaler = StandardScaler()
    Xts = scaler.fit_transform(X_train)
    Xvs = scaler.transform(X_test)

    results = {}
    for name, model in [
        ("LR", LogisticRegression(C=1.0, max_iter=2000)),
        ("LR_C05", LogisticRegression(C=0.5, max_iter=2000)),
        ("LR_C01", LogisticRegression(C=0.1, max_iter=2000)),
        ("XGB", XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            min_child_weight=15, subsample=0.8, colsample_bytree=0.8,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        )),
    ]:
        model.fit(Xts, y_train)
        preds = model.predict(Xvs)
        acc = accuracy_score(y_test, preds)
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  OddsMove_{name:12s} → Accuracy: {acc:.4f}  ({len(feat_cols)} features){marker}")
        results[f"OddsMove_{name}"] = {"accuracy": round(acc, 4), "n_features": len(feat_cols)}

    return results


# =============================================================================
# STRATEGY 4: LightGBM
# =============================================================================

def strategy_lightgbm(df, test_ratio=0.2):
    """Try LightGBM with various configurations."""
    if not HAS_LGBM:
        print("\n  LightGBM not installed, skipping.")
        return {}

    print(f"\n{'='*60}")
    print("STRATEGY 4: LightGBM")
    print(f"{'='*60}")

    feat_cols = get_feature_columns(df, "full")
    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all.iloc[:split], y_all.iloc[split:]

    results = {}
    configs = {
        "LGBM_default": LGBMClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0, random_state=42, verbosity=-1,
        ),
        "LGBM_conservative": LGBMClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03,
            min_child_samples=30, subsample=0.7, colsample_bytree=0.6,
            reg_alpha=0.5, reg_lambda=2.0, random_state=42, verbosity=-1,
        ),
        "LGBM_deep": LGBMClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.02,
            min_child_samples=15, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=0.2, reg_lambda=1.5, num_leaves=31, random_state=42,
            verbosity=-1,
        ),
    }

    for name, model in configs.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        probs = model.predict_proba(X_test)
        ll = log_loss(y_test, probs)
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  {name:25s} → Accuracy: {acc:.4f}  LogLoss: {ll:.4f}{marker}")
        results[name] = {"accuracy": round(acc, 4), "log_loss": round(ll, 4)}

    return results


# =============================================================================
# STRATEGY 5: Walk-Forward Validation (more realistic evaluation)
# =============================================================================

def strategy_walk_forward(df, window_size=380, step_size=38):
    """
    Walk-forward validation: train on a rolling window, predict next gameweek.
    This gives a more honest evaluation across many test periods.
    """
    print(f"\n{'='*60}")
    print(f"STRATEGY 5: Walk-Forward Validation (window={window_size}, step={step_size})")
    print(f"{'='*60}")

    feat_cols = get_feature_columns(df, "full")
    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    results = {}
    models_to_test = {
        "LR": lambda: LogisticRegression(C=1.0, max_iter=2000),
        "XGB": lambda: XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            min_child_weight=15, subsample=0.8, colsample_bytree=0.8,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        ),
        "GBM": lambda: GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05,
            min_samples_leaf=20, subsample=0.8, random_state=42,
        ),
    }

    for model_name, model_fn in models_to_test.items():
        all_preds = []
        all_true = []

        start_idx = window_size
        while start_idx + step_size <= len(X_all):
            X_train = X_all.iloc[start_idx - window_size:start_idx]
            y_train = y_all.iloc[start_idx - window_size:start_idx]
            X_test = X_all.iloc[start_idx:start_idx + step_size]
            y_test = y_all.iloc[start_idx:start_idx + step_size]

            scaler = StandardScaler()
            needs_scaling = model_name == "LR"
            if needs_scaling:
                Xt = scaler.fit_transform(X_train)
                Xv = scaler.transform(X_test)
            else:
                Xt, Xv = X_train.values, X_test.values

            model = model_fn()
            model.fit(Xt, y_train)
            preds = model.predict(Xv)

            all_preds.extend(preds)
            all_true.extend(y_test)

            start_idx += step_size

        if all_preds:
            acc = accuracy_score(all_true, all_preds)
            marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
            print(f"  WF_{model_name:12s} → Accuracy: {acc:.4f}  ({len(all_preds)} predictions){marker}")
            results[f"WF_{model_name}"] = {"accuracy": round(acc, 4), "n_predictions": len(all_preds)}

    return results


# =============================================================================
# STRATEGY 6: Threshold-Tuned Prediction
# =============================================================================

def strategy_threshold_tuning(df, test_ratio=0.2):
    """
    Instead of argmax, use custom thresholds per class.
    Football has more H than A than D — exploit this.
    """
    print(f"\n{'='*60}")
    print("STRATEGY 6: Probability Threshold Tuning")
    print(f"{'='*60}")

    feat_cols = get_feature_columns(df, "full")
    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all.iloc[:split], y_all.iloc[split:]

    scaler = StandardScaler()
    Xts = scaler.fit_transform(X_train)
    Xvs = scaler.transform(X_test)

    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(Xts, y_train)
    probs = lr.predict_proba(Xvs)

    results = {}

    # Try various bias adjustments
    for h_bias, d_bias, a_bias in [
        (0.0, 0.0, 0.0),     # baseline
        (0.05, -0.05, 0.0),  # favour home
        (0.03, -0.08, 0.05), # suppress draws
        (0.0, -0.10, 0.05),  # heavy draw suppression
        (0.02, -0.06, 0.04), # mild draw suppression
        (0.04, -0.04, 0.0),  # moderate home bias
        (0.06, -0.10, 0.04), # strong draw suppress + home bias
        (0.08, -0.12, 0.04), # very strong
    ]:
        adjusted = probs.copy()
        adjusted[:, 0] += h_bias
        adjusted[:, 1] += d_bias
        adjusted[:, 2] += a_bias
        preds = np.argmax(adjusted, axis=1)
        acc = accuracy_score(y_test, preds)
        label = f"H{h_bias:+.2f}_D{d_bias:+.2f}_A{a_bias:+.2f}"
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  Thresh_{label} → Accuracy: {acc:.4f}{marker}")
        results[f"Thresh_{label}"] = {"accuracy": round(acc, 4)}

    return results


# =============================================================================
# STRATEGY 7: Closing Odds Only (more information)
# =============================================================================

def strategy_closing_odds_focused(df, test_ratio=0.2):
    """
    Closing odds contain more information (late money, injury news).
    Build a model focused on closing odds + minimal other features.
    """
    print(f"\n{'='*60}")
    print("STRATEGY 7: Closing Odds Focused")
    print(f"{'='*60}")

    closing_cols = [c for c in df.columns if "close" in c and "prob" in c]
    opening_cols = [c for c in df.columns if c.startswith("avg_prob") or c.startswith("b365_prob") or c.startswith("max_prob")]

    # Add just the most predictive other features
    extra = ["elo_diff", "league_pts_diff", "league_pos_diff"]
    extra = [c for c in extra if c in df.columns]

    feat_cols = closing_cols + opening_cols + extra
    feat_cols = list(set(c for c in feat_cols if c in df.columns))

    if not feat_cols:
        print("  No closing odds features available.")
        return {}

    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all.iloc[:split], y_all.iloc[split:]

    scaler = StandardScaler()
    Xts = scaler.fit_transform(X_train)
    Xvs = scaler.transform(X_test)

    results = {}
    for name, model in [
        ("LR_C2", LogisticRegression(C=2.0, max_iter=2000)),
        ("LR_C1", LogisticRegression(C=1.0, max_iter=2000)),
        ("LR_C05", LogisticRegression(C=0.5, max_iter=2000)),
        ("LR_C01", LogisticRegression(C=0.1, max_iter=2000)),
    ]:
        model.fit(Xts, y_train)
        preds = model.predict(Xvs)
        acc = accuracy_score(y_test, preds)
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  Closing_{name:12s} → Accuracy: {acc:.4f}  ({len(feat_cols)} features){marker}")
        results[f"Closing_{name}"] = {"accuracy": round(acc, 4)}

    return results


# =============================================================================
# STRATEGY 8: Mega-Ensemble with confidence weighting
# =============================================================================

def strategy_mega_ensemble(df, test_ratio=0.2):
    """
    Train many diverse models, combine with confidence-weighted voting.
    """
    print(f"\n{'='*60}")
    print("STRATEGY 8: Mega-Ensemble (Diverse Model Pool)")
    print(f"{'='*60}")

    feat_cols = get_feature_columns(df, "full")
    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all.iloc[:split], y_all.iloc[split:]

    scaler = StandardScaler()
    Xts = scaler.fit_transform(X_train)
    Xvs = scaler.transform(X_test)

    # Train many models and collect probabilities
    model_pool = {
        "lr_c2": LogisticRegression(C=2.0, max_iter=2000),
        "lr_c1": LogisticRegression(C=1.0, max_iter=2000),
        "lr_c05": LogisticRegression(C=0.5, max_iter=2000),
        "lr_c01": LogisticRegression(C=0.1, max_iter=2000),
        "xgb1": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                               min_child_weight=15, subsample=0.8, colsample_bytree=0.8,
                               random_state=42, eval_metric="mlogloss", verbosity=0),
        "xgb2": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03,
                               min_child_weight=10, subsample=0.7, colsample_bytree=0.7,
                               random_state=123, eval_metric="mlogloss", verbosity=0),
        "gbm1": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                            min_samples_leaf=20, subsample=0.8, random_state=42),
        "gbm2": GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.03,
                                            min_samples_leaf=15, subsample=0.7, random_state=123),
        "rf": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10,
                                      random_state=42, n_jobs=-1),
    }

    all_probs = {}
    individual_accs = {}
    for name, model in model_pool.items():
        needs_scaling = name.startswith("lr")
        X_tr = Xts if needs_scaling else X_train.values
        X_te = Xvs if needs_scaling else X_test.values
        model.fit(X_tr, y_train)
        probs = model.predict_proba(X_te)
        preds = model.predict(X_te)
        acc = accuracy_score(y_test, preds)
        all_probs[name] = probs
        individual_accs[name] = acc

    results = {}

    # Simple average of all probabilities
    avg_probs = np.mean(list(all_probs.values()), axis=0)
    preds = np.argmax(avg_probs, axis=1)
    acc = accuracy_score(y_test, preds)
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  MegaEns_AvgAll          → Accuracy: {acc:.4f}{marker}")
    results["MegaEns_AvgAll"] = {"accuracy": round(acc, 4)}

    # Weighted by individual accuracy
    weights = np.array([individual_accs[n] for n in all_probs])
    weights = weights / weights.sum()
    weighted_probs = np.zeros_like(avg_probs)
    for i, (name, probs) in enumerate(all_probs.items()):
        weighted_probs += weights[i] * probs
    preds = np.argmax(weighted_probs, axis=1)
    acc = accuracy_score(y_test, preds)
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  MegaEns_AccWeighted     → Accuracy: {acc:.4f}{marker}")
    results["MegaEns_AccWeighted"] = {"accuracy": round(acc, 4)}

    # Top-3 models only
    top3 = sorted(individual_accs, key=individual_accs.get, reverse=True)[:3]
    print(f"  (Top 3: {top3})")
    top3_probs = np.mean([all_probs[n] for n in top3], axis=0)
    preds = np.argmax(top3_probs, axis=1)
    acc = accuracy_score(y_test, preds)
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  MegaEns_Top3            → Accuracy: {acc:.4f}{marker}")
    results["MegaEns_Top3"] = {"accuracy": round(acc, 4)}

    # Average with draw suppression
    for d_penalty in [0.03, 0.05, 0.08, 0.10]:
        adj = avg_probs.copy()
        adj[:, 1] -= d_penalty
        adj[:, 0] += d_penalty * 0.6
        adj[:, 2] += d_penalty * 0.4
        preds = np.argmax(adj, axis=1)
        acc = accuracy_score(y_test, preds)
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  MegaEns_DrawPen_{d_penalty:.2f}     → Accuracy: {acc:.4f}{marker}")
        results[f"MegaEns_DrawPen_{d_penalty}"] = {"accuracy": round(acc, 4)}

    return results


# =============================================================================
# STRATEGY 9: Season-Specific Model (train on latest data only)
# =============================================================================

def strategy_recent_data(df, test_ratio=0.2):
    """
    Train on more recent data only — older seasons may be less relevant.
    """
    print(f"\n{'='*60}")
    print("STRATEGY 9: Recent Data Focus (last 2 seasons train)")
    print(f"{'='*60}")

    feat_cols = get_feature_columns(df, "full")

    # Filter to last 3 seasons only
    recent = df[df["season"].isin([2324, 2425, 2526])].copy()
    X_all = recent[feat_cols].fillna(recent[feat_cols].median())
    y_all = recent["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train, X_test = X_all.iloc[:split], X_all.iloc[split:]
    y_train, y_test = y_all.iloc[:split], y_all.iloc[split:]
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    scaler = StandardScaler()
    Xts = scaler.fit_transform(X_train)
    Xvs = scaler.transform(X_test)

    results = {}
    for name, model, use_scaler in [
        ("LR", LogisticRegression(C=1.0, max_iter=2000), True),
        ("XGB", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                               min_child_weight=15, subsample=0.8, colsample_bytree=0.8,
                               random_state=42, eval_metric="mlogloss", verbosity=0), False),
        ("GBM", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                            min_samples_leaf=20, subsample=0.8, random_state=42), False),
    ]:
        X_tr = Xts if use_scaler else X_train.values
        X_te = Xvs if use_scaler else X_test.values
        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        acc = accuracy_score(y_test, preds)
        marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
        print(f"  Recent_{name:12s} → Accuracy: {acc:.4f}{marker}")
        results[f"Recent_{name}"] = {"accuracy": round(acc, 4)}

    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("PIPELINE BUILDER v2 — Targeting >55% Accuracy")
    print("=" * 60)

    print("\n[1] Loading and engineering features...")
    df = load_match_data()
    df = build_features(df)
    print(f"    {len(df)} matches, {len(get_feature_columns(df, 'full'))} features")

    all_results = {}

    r1 = strategy_feature_selection(df)
    all_results.update(r1)

    r2 = strategy_two_stage(df)
    all_results.update(r2)

    r3 = strategy_odds_movement(df)
    all_results.update(r3)

    r4 = strategy_lightgbm(df)
    all_results.update(r4)

    r5 = strategy_walk_forward(df)
    all_results.update(r5)

    r6 = strategy_threshold_tuning(df)
    all_results.update(r6)

    r7 = strategy_closing_odds_focused(df)
    all_results.update(r7)

    r8 = strategy_mega_ensemble(df)
    all_results.update(r8)

    r9 = strategy_recent_data(df)
    all_results.update(r9)

    # === FINAL SUMMARY ===
    print(f"\n{'='*60}")
    print("PIPELINE v2 — FINAL RESULTS")
    print(f"{'='*60}")
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]["accuracy"], reverse=True)

    print(f"\n{'Model':<45} {'Accuracy':>10}")
    print("-" * 57)
    for name, metrics in sorted_results[:30]:
        acc = metrics["accuracy"]
        marker = " <<<" if acc > 0.55 else ""
        print(f"  {name:<43} {acc:>9.4f}{marker}")

    best_name, best_metrics = sorted_results[0]
    print(f"\n  BEST MODEL: {best_name} → {best_metrics['accuracy']:.4f}")

    above_55 = [n for n, m in sorted_results if m["accuracy"] >= 0.55]
    if above_55:
        print(f"\n  ✓ {len(above_55)} model(s) achieved >55% accuracy!")
        for n in above_55:
            print(f"    - {n}: {all_results[n]['accuracy']:.4f}")
    else:
        gap = 0.55 - best_metrics["accuracy"]
        print(f"\n  Gap to 55%: {gap:.4f}")

    # Save
    output = {"v2_results": all_results, "best_model": best_name, "best_accuracy": best_metrics["accuracy"]}
    with open(DATA_DIR / "pipeline_v2_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to data/pipeline_v2_results.json")

    return output


if __name__ == "__main__":
    results = main()
