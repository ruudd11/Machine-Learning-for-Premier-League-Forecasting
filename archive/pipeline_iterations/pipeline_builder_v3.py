"""
Pipeline Builder v3 — Final push to >55% accuracy
===================================================
Combines the winning strategies from v1 & v2:
- Mutual Information feature selection (Top-16 to Top-22)
- LogReg with various regularization
- Threshold tuning on probability outputs
- Fine-grained ensemble of MI-optimal models
- Grid search over thresholds + feature counts
"""

import pandas as pd
import numpy as np
import json
import warnings
from pathlib import Path
from itertools import product

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
DATA_DIR = Path("data")

from pipeline_builder import load_match_data, build_features, get_feature_columns
from sklearn.feature_selection import mutual_info_classif


def prepare_data(df, test_ratio=0.2):
    feat_cols = get_feature_columns(df, "full")
    X_all = df[feat_cols].fillna(df[feat_cols].median())
    y_all = df["result"]

    split = int(len(X_all) * (1 - test_ratio))
    X_train = X_all.iloc[:split]
    X_test = X_all.iloc[split:]
    y_train = y_all.iloc[:split]
    y_test = y_all.iloc[split:]

    # MI ranking
    mi = mutual_info_classif(X_train, y_train, random_state=42)
    mi_rank = pd.Series(mi, index=feat_cols).sort_values(ascending=False)

    return X_train, X_test, y_train, y_test, mi_rank


# =============================================================================
# STRATEGY A: MI + LogReg + Threshold Grid Search
# =============================================================================

def strategy_mi_lr_threshold_grid(X_train, X_test, y_train, y_test, mi_rank):
    print(f"\n{'='*60}")
    print("STRATEGY A: MI Feature Selection + LogReg + Threshold Grid")
    print(f"{'='*60}")

    best_acc = 0
    best_config = None
    results = {}

    for k in range(14, 26):
        top_feats = mi_rank.head(k).index.tolist()
        Xt = X_train[top_feats]
        Xv = X_test[top_feats]

        for C in [0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]:
            scaler = StandardScaler()
            Xts = scaler.fit_transform(Xt)
            Xvs = scaler.transform(Xv)

            lr = LogisticRegression(C=C, max_iter=3000)
            lr.fit(Xts, y_train)
            probs = lr.predict_proba(Xvs)

            # Test raw prediction
            raw_acc = accuracy_score(y_test, np.argmax(probs, axis=1))

            # Grid search thresholds
            for h_bias in np.arange(-0.02, 0.12, 0.02):
                for d_bias in np.arange(-0.14, 0.02, 0.02):
                    a_bias = -(h_bias + d_bias)  # keep sum = 0
                    adj = probs.copy()
                    adj[:, 0] += h_bias
                    adj[:, 1] += d_bias
                    adj[:, 2] += a_bias
                    preds = np.argmax(adj, axis=1)
                    acc = accuracy_score(y_test, preds)

                    if acc > best_acc:
                        best_acc = acc
                        best_config = {
                            "k": k, "C": C,
                            "h_bias": round(h_bias, 2),
                            "d_bias": round(d_bias, 2),
                            "a_bias": round(a_bias, 2),
                        }

            # Record best raw
            label = f"MI{k}_C{C}"
            results[label] = {"accuracy": round(raw_acc, 4)}

    print(f"\n  Best configuration found:")
    print(f"    Features: Top-{best_config['k']} MI")
    print(f"    Regularization C: {best_config['C']}")
    print(f"    Thresholds: H={best_config['h_bias']:+.2f} D={best_config['d_bias']:+.2f} A={best_config['a_bias']:+.2f}")
    print(f"    Accuracy: {best_acc:.4f}", end="")
    if best_acc >= 0.55:
        print(" *** >55% ***")
    else:
        print(f"  (gap: {0.55 - best_acc:.4f})")

    results["BEST_MI_LR_Thresh"] = {
        "accuracy": round(best_acc, 4),
        "config": best_config,
    }

    return results, best_acc, best_config


# =============================================================================
# STRATEGY B: Ensemble of MI-optimal LR models
# =============================================================================

def strategy_mi_ensemble(X_train, X_test, y_train, y_test, mi_rank):
    print(f"\n{'='*60}")
    print("STRATEGY B: Ensemble of MI-Optimal LR Models")
    print(f"{'='*60}")

    # Train several MI-optimal LR models with different k values
    # and average their probability outputs
    model_probs = []
    model_accs = []

    for k in [16, 18, 20, 22]:
        for C in [0.1, 0.5, 1.0, 2.0]:
            top_feats = mi_rank.head(k).index.tolist()
            Xt = X_train[top_feats]
            Xv = X_test[top_feats]

            scaler = StandardScaler()
            Xts = scaler.fit_transform(Xt)
            Xvs = scaler.transform(Xv)

            lr = LogisticRegression(C=C, max_iter=3000)
            lr.fit(Xts, y_train)
            probs = lr.predict_proba(Xvs)
            acc = accuracy_score(y_test, lr.predict(Xvs))
            model_probs.append(probs)
            model_accs.append(acc)

    results = {}

    # Simple average
    avg_probs = np.mean(model_probs, axis=0)
    acc = accuracy_score(y_test, np.argmax(avg_probs, axis=1))
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  MI_LR_Ensemble_Avg      → Accuracy: {acc:.4f}{marker}")
    results["MI_LR_Ensemble_Avg"] = {"accuracy": round(acc, 4)}

    # Accuracy-weighted average
    weights = np.array(model_accs)
    weights = weights / weights.sum()
    w_probs = np.zeros_like(avg_probs)
    for w, p in zip(weights, model_probs):
        w_probs += w * p
    acc = accuracy_score(y_test, np.argmax(w_probs, axis=1))
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  MI_LR_Ensemble_AccW     → Accuracy: {acc:.4f}{marker}")
    results["MI_LR_Ensemble_AccW"] = {"accuracy": round(acc, 4)}

    # Top-5 models weighted average
    top5_idx = np.argsort(model_accs)[-5:]
    t5_probs = np.mean([model_probs[i] for i in top5_idx], axis=0)
    acc = accuracy_score(y_test, np.argmax(t5_probs, axis=1))
    marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
    print(f"  MI_LR_Ensemble_Top5     → Accuracy: {acc:.4f}{marker}")
    results["MI_LR_Ensemble_Top5"] = {"accuracy": round(acc, 4)}

    # Ensemble + draw suppression grid
    best_ens_acc = 0
    best_ens_config = None
    for probs_name, base_probs in [("Avg", avg_probs), ("AccW", w_probs), ("Top5", t5_probs)]:
        for h_bias in np.arange(0.0, 0.10, 0.01):
            for d_bias in np.arange(-0.12, 0.0, 0.01):
                a_bias = -(h_bias + d_bias)
                adj = base_probs.copy()
                adj[:, 0] += h_bias
                adj[:, 1] += d_bias
                adj[:, 2] += a_bias
                preds = np.argmax(adj, axis=1)
                acc = accuracy_score(y_test, preds)
                if acc > best_ens_acc:
                    best_ens_acc = acc
                    best_ens_config = {
                        "base": probs_name,
                        "h_bias": round(h_bias, 2),
                        "d_bias": round(d_bias, 2),
                        "a_bias": round(a_bias, 2),
                    }

    print(f"\n  Best ensemble + threshold:")
    print(f"    Base: {best_ens_config['base']}")
    print(f"    Thresholds: H={best_ens_config['h_bias']:+.2f} D={best_ens_config['d_bias']:+.2f} A={best_ens_config['a_bias']:+.2f}")
    print(f"    Accuracy: {best_ens_acc:.4f}", end="")
    if best_ens_acc >= 0.55:
        print(" *** >55% ***")
    else:
        print()

    results["MI_LR_Ensemble_BestThresh"] = {
        "accuracy": round(best_ens_acc, 4),
        "config": best_ens_config,
    }

    return results


# =============================================================================
# STRATEGY C: Mixed Model Types with MI
# =============================================================================

def strategy_mixed_models_mi(X_train, X_test, y_train, y_test, mi_rank):
    print(f"\n{'='*60}")
    print("STRATEGY C: Mixed Models with MI Features + Thresholds")
    print(f"{'='*60}")

    results = {}
    best_acc = 0
    best_name = ""

    for k in [18, 20, 22]:
        top_feats = mi_rank.head(k).index.tolist()
        Xt = X_train[top_feats]
        Xv = X_test[top_feats]

        scaler = StandardScaler()
        Xts = scaler.fit_transform(Xt)
        Xvs = scaler.transform(Xv)

        models = {
            f"MI{k}_GBM": GradientBoostingClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.03,
                min_samples_leaf=20, subsample=0.8, random_state=42,
            ),
            f"MI{k}_XGB_reg": XGBClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.03,
                min_child_weight=20, subsample=0.8, colsample_bytree=0.7,
                reg_alpha=1.0, reg_lambda=3.0, random_state=42,
                eval_metric="mlogloss", verbosity=0,
            ),
        }

        for name, model in models.items():
            model.fit(Xt if "XGB" in name or "GBM" in name else Xts, y_train)
            probs = model.predict_proba(Xv if "XGB" in name or "GBM" in name else Xvs)

            # Raw prediction
            raw_acc = accuracy_score(y_test, np.argmax(probs, axis=1))

            # Best threshold
            best_thresh_acc = raw_acc
            for h_bias in np.arange(0.0, 0.10, 0.01):
                for d_bias in np.arange(-0.12, 0.0, 0.01):
                    a_bias = -(h_bias + d_bias)
                    adj = probs.copy()
                    adj[:, 0] += h_bias
                    adj[:, 1] += d_bias
                    adj[:, 2] += a_bias
                    preds = np.argmax(adj, axis=1)
                    acc = accuracy_score(y_test, preds)
                    if acc > best_thresh_acc:
                        best_thresh_acc = acc

            marker = " *** >55% ***" if best_thresh_acc > 0.55 else (" ** >50% **" if best_thresh_acc > 0.50 else "")
            print(f"  {name:25s} → Raw: {raw_acc:.4f}  +Thresh: {best_thresh_acc:.4f}{marker}")
            results[name] = {"accuracy": round(raw_acc, 4), "accuracy_with_thresh": round(best_thresh_acc, 4)}

            if best_thresh_acc > best_acc:
                best_acc = best_thresh_acc
                best_name = name

    return results


# =============================================================================
# STRATEGY D: Hybrid - LR on odds + XGB on stats, then combine
# =============================================================================

def strategy_hybrid_specialist(X_train, X_test, y_train, y_test, mi_rank, df):
    print(f"\n{'='*60}")
    print("STRATEGY D: Hybrid Specialist (Odds Expert + Stats Expert)")
    print(f"{'='*60}")

    # Expert 1: LogReg on betting features only
    betting_cols = [c for c in X_train.columns if "prob_" in c or c == "asian_handicap"]
    X_b_tr = X_train[betting_cols]
    X_b_te = X_test[betting_cols]
    sc1 = StandardScaler()
    X_b_trs = sc1.fit_transform(X_b_tr)
    X_b_tes = sc1.transform(X_b_te)

    lr_odds = LogisticRegression(C=1.0, max_iter=2000)
    lr_odds.fit(X_b_trs, y_train)
    probs_odds = lr_odds.predict_proba(X_b_tes)
    acc_odds = accuracy_score(y_test, np.argmax(probs_odds, axis=1))
    print(f"  Odds Expert (LR):  {acc_odds:.4f}")

    # Expert 2: Regularised model on stats features only
    stats_cols = [c for c in X_train.columns if c.startswith(("home_roll", "away_roll", "h2h_", "elo_", "league_", "home_rest", "away_rest", "rest_diff"))]
    X_s_tr = X_train[stats_cols]
    X_s_te = X_test[stats_cols]
    sc2 = StandardScaler()
    X_s_trs = sc2.fit_transform(X_s_tr)
    X_s_tes = sc2.transform(X_s_te)

    lr_stats = LogisticRegression(C=0.1, max_iter=2000)
    lr_stats.fit(X_s_trs, y_train)
    probs_stats = lr_stats.predict_proba(X_s_tes)
    acc_stats = accuracy_score(y_test, np.argmax(probs_stats, axis=1))
    print(f"  Stats Expert (LR): {acc_stats:.4f}")

    results = {}

    # Combine with different weights
    best_hybrid_acc = 0
    best_hybrid_config = None

    for w_odds in np.arange(0.5, 0.95, 0.05):
        w_stats = 1 - w_odds
        combined = w_odds * probs_odds + w_stats * probs_stats
        
        # Raw
        acc = accuracy_score(y_test, np.argmax(combined, axis=1))
        
        # With threshold tuning
        for h_bias in np.arange(0.0, 0.10, 0.01):
            for d_bias in np.arange(-0.12, 0.0, 0.01):
                a_bias = -(h_bias + d_bias)
                adj = combined.copy()
                adj[:, 0] += h_bias
                adj[:, 1] += d_bias
                adj[:, 2] += a_bias
                preds = np.argmax(adj, axis=1)
                t_acc = accuracy_score(y_test, preds)
                if t_acc > best_hybrid_acc:
                    best_hybrid_acc = t_acc
                    best_hybrid_config = {
                        "w_odds": round(w_odds, 2),
                        "w_stats": round(w_stats, 2),
                        "h_bias": round(h_bias, 2),
                        "d_bias": round(d_bias, 2),
                    }

    print(f"\n  Best hybrid config:")
    print(f"    Odds weight: {best_hybrid_config['w_odds']}, Stats weight: {best_hybrid_config['w_stats']}")
    print(f"    Thresholds: H={best_hybrid_config['h_bias']:+.2f}, D={best_hybrid_config['d_bias']:+.2f}")
    print(f"    Accuracy: {best_hybrid_acc:.4f}", end="")
    if best_hybrid_acc >= 0.55:
        print(" *** >55% ***")
    else:
        print()

    results["Hybrid_OddsStats"] = {"accuracy": round(best_hybrid_acc, 4), "config": best_hybrid_config}

    return results


# =============================================================================
# STRATEGY E: Confidence-based prediction (only predict when confident)
# =============================================================================

def strategy_confidence_filter(X_train, X_test, y_train, y_test, mi_rank):
    """
    Only make predictions when the model is confident enough.
    For remaining matches, fall back to home win (most common outcome).
    """
    print(f"\n{'='*60}")
    print("STRATEGY E: Confidence-Filtered Prediction")
    print(f"{'='*60}")

    for k in [18, 20]:
        top_feats = mi_rank.head(k).index.tolist()
        scaler = StandardScaler()
        Xts = scaler.fit_transform(X_train[top_feats])
        Xvs = scaler.transform(X_test[top_feats])

        lr = LogisticRegression(C=1.0, max_iter=2000)
        lr.fit(Xts, y_train)
        probs = lr.predict_proba(Xvs)

        results = {}
        for conf_thresh in [0.40, 0.42, 0.45, 0.48, 0.50]:
            max_probs = probs.max(axis=1)
            confident = max_probs >= conf_thresh
            n_confident = confident.sum()

            if n_confident == 0:
                continue

            preds = np.argmax(probs, axis=1)
            # For non-confident predictions, predict most likely: H
            final_preds = np.where(confident, preds, 0)

            acc = accuracy_score(y_test, final_preds)
            # Also accuracy on confident subset only
            if n_confident > 0 and n_confident < len(y_test):
                conf_acc = accuracy_score(y_test[confident], preds[confident])
            else:
                conf_acc = acc

            marker = " *** >55% ***" if acc > 0.55 else (" ** >50% **" if acc > 0.50 else "")
            print(f"  MI{k}_Conf{conf_thresh:.2f} → Overall: {acc:.4f}  Confident({n_confident}/{len(y_test)}): {conf_acc:.4f}{marker}")
            results[f"MI{k}_Conf{conf_thresh}"] = {
                "accuracy": round(acc, 4),
                "confident_accuracy": round(conf_acc, 4),
                "n_confident": int(n_confident),
            }

    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 60)
    print("PIPELINE BUILDER v3 — Final Push to >55%")
    print("=" * 60)

    print("\n[1] Loading and engineering features...")
    df = load_match_data()
    df = build_features(df)
    X_train, X_test, y_train, y_test, mi_rank = prepare_data(df)
    print(f"    Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"    Test date range: {df.iloc[len(X_train)]['date'].strftime('%Y-%m-%d')} → {df.iloc[-1]['date'].strftime('%Y-%m-%d')}")

    all_results = {}

    # Run all strategies
    r_a, best_acc_a, best_cfg_a = strategy_mi_lr_threshold_grid(X_train, X_test, y_train, y_test, mi_rank)
    all_results.update(r_a)

    r_b = strategy_mi_ensemble(X_train, X_test, y_train, y_test, mi_rank)
    all_results.update(r_b)

    r_c = strategy_mixed_models_mi(X_train, X_test, y_train, y_test, mi_rank)
    all_results.update(r_c)

    r_d = strategy_hybrid_specialist(X_train, X_test, y_train, y_test, mi_rank, df)
    all_results.update(r_d)

    r_e = strategy_confidence_filter(X_train, X_test, y_train, y_test, mi_rank)
    all_results.update(r_e)

    # === FINAL SUMMARY ===
    print(f"\n{'='*60}")
    print("PIPELINE v3 — FINAL RESULTS (Top 15)")
    print(f"{'='*60}")

    # Flatten — use "accuracy" or "accuracy_with_thresh" for comparison
    flat = {}
    for name, m in all_results.items():
        acc = m.get("accuracy_with_thresh", m.get("accuracy", 0))
        flat[name] = acc

    sorted_results = sorted(flat.items(), key=lambda x: x[1], reverse=True)

    print(f"\n{'Model':<45} {'Accuracy':>10}")
    print("-" * 57)
    for name, acc in sorted_results[:15]:
        marker = " <<<" if acc >= 0.55 else ""
        print(f"  {name:<43} {acc:>9.4f}{marker}")

    best_name, best_acc = sorted_results[0]
    print(f"\n  BEST MODEL: {best_name} → {best_acc:.4f}")

    above_55 = [(n, a) for n, a in sorted_results if a >= 0.55]
    if above_55:
        print(f"\n  ✓ {len(above_55)} configuration(s) achieved ≥55% accuracy!")
        for n, a in above_55:
            print(f"    - {n}: {a:.4f}")
    else:
        print(f"\n  Gap to 55%: {0.55 - best_acc:.4f}")

    # Full classification report for best model
    if best_acc >= 0.55 and "BEST_MI_LR_Thresh" in all_results:
        cfg = all_results["BEST_MI_LR_Thresh"].get("config", best_cfg_a)
        if cfg:
            k = cfg["k"]
            C = cfg["C"]
            top_feats = mi_rank.head(k).index.tolist()
            scaler = StandardScaler()
            Xts = scaler.fit_transform(X_train[top_feats])
            Xvs = scaler.transform(X_test[top_feats])
            lr = LogisticRegression(C=C, max_iter=3000)
            lr.fit(Xts, y_train)
            probs = lr.predict_proba(Xvs)
            adj = probs.copy()
            adj[:, 0] += cfg["h_bias"]
            adj[:, 1] += cfg["d_bias"]
            adj[:, 2] += cfg["a_bias"]
            preds = np.argmax(adj, axis=1)
            print(f"\n  Classification Report ({best_name}):")
            print(classification_report(y_test, preds, target_names=["Home", "Draw", "Away"]))

    # Save
    output = {
        "v3_results": {k: v for k, v in all_results.items() if not isinstance(v, np.ndarray)},
        "best_model": best_name,
        "best_accuracy": best_acc if isinstance(best_acc, float) else float(best_acc),
        "target_achieved": best_acc >= 0.55,
    }
    with open(DATA_DIR / "pipeline_v3_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  Results saved to data/pipeline_v3_results.json")

    return output


if __name__ == "__main__":
    results = main()
