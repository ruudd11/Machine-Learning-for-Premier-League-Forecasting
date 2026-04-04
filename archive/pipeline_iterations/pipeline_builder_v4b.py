"""
Pipeline Builder v4b — Walk-Forward Cross-Validation
=====================================================
Uses rolling walk-forward windows across all 4 seasons for
robust accuracy measurement + honest threshold tuning.

Each fold: train on past N matches → tune on next chunk → test on next chunk
"""

import pandas as pd
import numpy as np
import json
import warnings
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import mutual_info_classif
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
DATA_DIR = Path("data")

from pipeline_builder import load_match_data, build_features, get_feature_columns
from pipeline_builder_v4 import (
    add_momentum_features, add_scoring_patterns,
    add_odds_derived_features, get_all_feature_columns,
)


def walk_forward_evaluate(df, model_name, model_factory, feature_selector,
                          val_size=76, test_size=76, step=76,
                          min_train=380, tune_thresholds=True):
    """
    Walk-forward evaluation with proper val/test per fold.

    Each fold:
    1. Train on [0 : fold_start]
    2. Tune thresholds on [fold_start : fold_start + val_size]
    3. Evaluate on [fold_start + val_size : fold_start + val_size + test_size]

    step = how far to advance between folds (76 ≈ 2 gameweeks)
    """
    subset = df.dropna(subset=["result"]).copy()
    all_feat_cols = get_all_feature_columns(subset)
    n = len(subset)

    fold_results = []
    all_test_preds = []
    all_test_true = []

    fold = 0
    fold_start = min_train

    while fold_start + val_size + test_size <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + test_size

        X_all = subset[all_feat_cols].copy()
        y_all = subset["result"].copy()

        X_train = X_all.iloc[:train_end]
        y_train = y_all.iloc[:train_end]
        X_val = X_all.iloc[fold_start:val_end]
        y_val = y_all.iloc[fold_start:val_end]
        X_test = X_all.iloc[val_end:test_end]
        y_test = y_all.iloc[val_end:test_end]

        # Impute with training medians
        medians = X_train.median()
        X_train = X_train.fillna(medians)
        X_val = X_val.fillna(medians)
        X_test = X_test.fillna(medians)

        # Feature selection on training data
        selected_feats = feature_selector(X_train, y_train, all_feat_cols)
        X_tr = X_train[selected_feats]
        X_v = X_val[selected_feats]
        X_te = X_test[selected_feats]

        # Scale
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_v_s = scaler.transform(X_v)
        X_te_s = scaler.transform(X_te)

        # Train model
        model = model_factory()
        needs_scaled = "LR" in model_name or "LogReg" in model_name
        model.fit(X_tr_s if needs_scaled else X_tr, y_train)

        val_probs = model.predict_proba(X_v_s if needs_scaled else X_v)
        test_probs = model.predict_proba(X_te_s if needs_scaled else X_te)

        # Raw test accuracy
        raw_preds = np.argmax(test_probs, axis=1)
        raw_acc = accuracy_score(y_test, raw_preds)

        # Threshold tuning on validation
        best_thr = (0.0, 0.0, 0.0)
        if tune_thresholds:
            best_val_acc = accuracy_score(y_val, np.argmax(val_probs, axis=1))
            for h_bias in np.arange(-0.03, 0.08, 0.01):
                for d_bias in np.arange(-0.10, 0.02, 0.01):
                    a_bias = -(h_bias + d_bias)
                    adj = val_probs.copy()
                    adj[:, 0] += h_bias
                    adj[:, 1] += d_bias
                    adj[:, 2] += a_bias
                    vacc = accuracy_score(y_val, np.argmax(adj, axis=1))
                    if vacc > best_val_acc:
                        best_val_acc = vacc
                        best_thr = (h_bias, d_bias, a_bias)

        adj_test = test_probs.copy()
        adj_test[:, 0] += best_thr[0]
        adj_test[:, 1] += best_thr[1]
        adj_test[:, 2] += best_thr[2]
        thr_preds = np.argmax(adj_test, axis=1)
        thr_acc = accuracy_score(y_test, thr_preds)

        fold_results.append({
            "fold": fold,
            "train_size": len(X_tr),
            "raw_acc": raw_acc,
            "thr_acc": thr_acc,
            "threshold": best_thr,
        })

        all_test_preds.extend(thr_preds.tolist())
        all_test_true.extend(y_test.tolist())

        fold += 1
        fold_start += step

    # Aggregate results
    raw_accs = [r["raw_acc"] for r in fold_results]
    thr_accs = [r["thr_acc"] for r in fold_results]
    overall_acc = accuracy_score(all_test_true, all_test_preds)

    return {
        "model": model_name,
        "n_folds": len(fold_results),
        "mean_raw_acc": np.mean(raw_accs),
        "std_raw_acc": np.std(raw_accs),
        "mean_thr_acc": np.mean(thr_accs),
        "std_thr_acc": np.std(thr_accs),
        "overall_acc": overall_acc,
        "total_test_matches": len(all_test_true),
        "fold_details": fold_results,
    }


def odds_baseline(df, val_size=76, test_size=76, step=76, min_train=380):
    """Simple odds baseline: always predict the favorite (lowest avg odds)."""
    subset = df.dropna(subset=["result", "AvgH", "AvgD", "AvgA"]).copy()
    n = len(subset)

    all_preds = []
    all_true = []
    fold_start = min_train

    while fold_start + val_size + test_size <= n:
        val_end = fold_start + val_size
        test_end = val_end + test_size

        test_chunk = subset.iloc[val_end:test_end]
        preds = test_chunk[["AvgH", "AvgD", "AvgA"]].values.argmin(axis=1)
        # AvgH=0 → Home(0), AvgD=1 → Draw(1), AvgA=2 → Away(2)
        all_preds.extend(preds.tolist())
        all_true.extend(test_chunk["result"].values.tolist())

        fold_start += step

    return accuracy_score(all_true, all_preds), len(all_true)


def mi_selector_factory(k):
    """Return a feature selector that picks top-k MI features."""
    def selector(X_train, y_train, all_feats):
        mi = mutual_info_classif(X_train, y_train, random_state=42)
        mi_rank = pd.Series(mi, index=all_feats).sort_values(ascending=False)
        return mi_rank.head(k).index.tolist()
    return selector


def odds_only_selector(X_train, y_train, all_feats):
    """Select only betting-odds features."""
    return [f for f in all_feats if "prob_" in f or f == "asian_handicap" or f.startswith("odds_")]


def run_pipeline():
    print("=" * 70)
    print("  PIPELINE v4b — WALK-FORWARD CROSS-VALIDATION")
    print("=" * 70)

    # Load and engineer features
    print("\n[1/2] Loading data and engineering features...")
    df = load_match_data()
    df = build_features(df)
    df = add_momentum_features(df)
    df = add_scoring_patterns(df)
    df = add_odds_derived_features(df)

    print(f"  Total matches: {len(df)}")
    print(f"  Date range: {df['date'].min().strftime('%Y-%m-%d')} → {df['date'].max().strftime('%Y-%m-%d')}")

    # Walk-forward settings
    # val=76 (~2 GW), test=76 (~2 GW), step=76 (non-overlapping tests)
    # min_train=380 (at least 1 full season)
    wf_params = dict(val_size=76, test_size=76, step=76, min_train=380)

    # Odds baseline
    print("\n[2/2] Evaluating models with walk-forward CV...")
    odds_acc, odds_n = odds_baseline(df, **wf_params)
    print(f"\n  ODDS BASELINE (favorite prediction): {odds_acc:.4f} over {odds_n} matches")

    # Models to evaluate
    models = [
        # LR with different MI feature counts
        ("LR_MI16_C05", lambda: LogisticRegression(C=0.5, max_iter=3000), mi_selector_factory(16)),
        ("LR_MI20_C05", lambda: LogisticRegression(C=0.5, max_iter=3000), mi_selector_factory(20)),
        ("LR_MI24_C05", lambda: LogisticRegression(C=0.5, max_iter=3000), mi_selector_factory(24)),
        ("LR_MI16_C01", lambda: LogisticRegression(C=0.1, max_iter=3000), mi_selector_factory(16)),
        ("LR_MI20_C01", lambda: LogisticRegression(C=0.1, max_iter=3000), mi_selector_factory(20)),
        ("LR_MI16_C10", lambda: LogisticRegression(C=1.0, max_iter=3000), mi_selector_factory(16)),
        ("LR_MI20_C10", lambda: LogisticRegression(C=1.0, max_iter=3000), mi_selector_factory(20)),
        ("LR_Odds_Only", lambda: LogisticRegression(C=0.5, max_iter=3000), odds_only_selector),
        # Balanced LR (to improve draw prediction)
        ("LR_Balanced_MI20", lambda: LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"), mi_selector_factory(20)),
        # GBM
        ("GBM_MI20", lambda: GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03,
            min_samples_leaf=20, subsample=0.8, random_state=42
        ), mi_selector_factory(20)),
        ("GBM_MI24", lambda: GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03,
            min_samples_leaf=20, subsample=0.8, random_state=42
        ), mi_selector_factory(24)),
        # LGBM
        ("LGBM_MI20", lambda: LGBMClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.02,
            min_child_weight=25, subsample=0.7, colsample_bytree=0.6,
            reg_alpha=2.0, reg_lambda=5.0, random_state=42, verbose=-1
        ), mi_selector_factory(20)),
        ("LGBM_MI24", lambda: LGBMClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.02,
            min_child_weight=25, subsample=0.7, colsample_bytree=0.6,
            reg_alpha=2.0, reg_lambda=5.0, random_state=42, verbose=-1
        ), mi_selector_factory(24)),
        # XGB
        ("XGB_MI20", lambda: XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03,
            min_child_weight=20, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=3.0, random_state=42,
            eval_metric="mlogloss", verbosity=0
        ), mi_selector_factory(20)),
        # RF
        ("RF_MI20", lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=15,
            random_state=42, n_jobs=-1
        ), mi_selector_factory(20)),
    ]

    results = []
    for name, factory, selector in models:
        print(f"\n  Evaluating {name}...")
        res = walk_forward_evaluate(df, name, factory, selector, **wf_params)
        results.append(res)
        print(f"    Folds: {res['n_folds']} | "
              f"Raw: {res['mean_raw_acc']:.4f}±{res['std_raw_acc']:.3f} | "
              f"+Thr: {res['mean_thr_acc']:.4f}±{res['std_thr_acc']:.3f} | "
              f"Overall: {res['overall_acc']:.4f} ({res['total_test_matches']} matches)")

    # Now try ensemble approaches using walk-forward
    print("\n\n  Evaluating ENSEMBLES...")
    ensemble_results = walk_forward_ensemble(df, **wf_params)

    # Summary
    print(f"\n{'='*70}")
    print("  WALK-FORWARD RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Model':<30s}  {'Raw':>6s}  {'±':>5s}  {'+Thr':>6s}  {'±':>5s}  {'Overall':>7s}  {'N':>4s}")
    print(f"  {'-'*30}  {'-'*6}  {'-'*5}  {'-'*6}  {'-'*5}  {'-'*7}  {'-'*4}")
    print(f"  {'ODDS BASELINE':<30s}  {odds_acc:6.4f}  {'':>5s}  {'':>6s}  {'':>5s}  {odds_acc:7.4f}  {odds_n:4d}")

    all_for_sort = []
    for r in results:
        print(f"  {r['model']:<30s}  {r['mean_raw_acc']:6.4f}  {r['std_raw_acc']:5.3f}  "
              f"{r['mean_thr_acc']:6.4f}  {r['std_thr_acc']:5.3f}  {r['overall_acc']:7.4f}  {r['total_test_matches']:4d}")
        all_for_sort.append((r['model'], r['overall_acc']))

    for name, acc in ensemble_results:
        all_for_sort.append((name, acc))

    print(f"\n  TOP 10 by overall accuracy:")
    for name, acc in sorted(all_for_sort, key=lambda x: x[1], reverse=True)[:10]:
        vs_odds = acc - odds_acc
        marker = " ***" if acc >= 0.58 else (" **" if acc >= 0.55 else (" *" if acc > odds_acc else ""))
        print(f"    {name:<35s} {acc:.4f}  (vs odds: {vs_odds:+.4f}){marker}")

    best_name, best_acc = max(all_for_sort, key=lambda x: x[1])
    print(f"\n  BEST MODEL: {best_name} → {best_acc:.4f}")
    print(f"  vs Odds baseline: {best_acc - odds_acc:+.4f}")

    # Save
    output = {
        "pipeline": "v4b_walk_forward",
        "odds_baseline": odds_acc,
        "results": {r["model"]: {
            "mean_raw": r["mean_raw_acc"],
            "mean_thr": r["mean_thr_acc"],
            "overall": r["overall_acc"],
            "n_matches": r["total_test_matches"],
        } for r in results},
        "best": {"model": best_name, "accuracy": best_acc},
    }
    with open(DATA_DIR / "pipeline_v4b_results.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"  Saved to data/pipeline_v4b_results.json")


def walk_forward_ensemble(df, val_size=76, test_size=76, step=76, min_train=380):
    """Walk-forward with ensemble averaging across models per fold."""
    subset = df.dropna(subset=["result"]).copy()
    all_feat_cols = get_all_feature_columns(subset)
    n = len(subset)

    # Model configs for ensemble
    model_configs = [
        ("lr05", lambda: LogisticRegression(C=0.5, max_iter=3000), True),
        ("lr01", lambda: LogisticRegression(C=0.1, max_iter=3000), True),
        ("lr10", lambda: LogisticRegression(C=1.0, max_iter=3000), True),
        ("gbm", lambda: GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03,
            min_samples_leaf=20, subsample=0.8, random_state=42), False),
        ("lgbm", lambda: LGBMClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.02,
            min_child_weight=25, subsample=0.7, colsample_bytree=0.6,
            reg_alpha=2.0, reg_lambda=5.0, random_state=42, verbose=-1), False),
    ]

    ens_all_preds = {
        "avg": [], "weighted": [], "top3": [],
        "avg_thr": [], "weighted_thr": [],
    }
    all_true = []

    fold_start = min_train
    fold = 0

    while fold_start + val_size + test_size <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + test_size

        X_all = subset[all_feat_cols].copy()
        y_all = subset["result"].copy()

        X_train = X_all.iloc[:train_end]
        y_train = y_all.iloc[:train_end]
        X_val = X_all.iloc[fold_start:val_end]
        y_val = y_all.iloc[fold_start:val_end]
        X_test = X_all.iloc[val_end:test_end]
        y_test = y_all.iloc[val_end:test_end]

        # Impute
        medians = X_train.median()
        X_train = X_train.fillna(medians)
        X_val = X_val.fillna(medians)
        X_test = X_test.fillna(medians)

        # MI selection
        mi = mutual_info_classif(X_train, y_train, random_state=42)
        mi_rank = pd.Series(mi, index=all_feat_cols).sort_values(ascending=False)
        top20 = mi_rank.head(20).index.tolist()

        Xtr = X_train[top20]
        Xv = X_val[top20]
        Xte = X_test[top20]

        scaler = StandardScaler()
        Xtrs = scaler.fit_transform(Xtr)
        Xvs = scaler.transform(Xv)
        Xtes = scaler.transform(Xte)

        model_val_probs = []
        model_test_probs = []
        model_val_accs = []

        for name, factory, use_scaled in model_configs:
            model = factory()
            model.fit(Xtrs if use_scaled else Xtr, y_train)
            vp = model.predict_proba(Xvs if use_scaled else Xv)
            tp = model.predict_proba(Xtes if use_scaled else Xte)
            vacc = accuracy_score(y_val, np.argmax(vp, axis=1))
            model_val_probs.append(vp)
            model_test_probs.append(tp)
            model_val_accs.append(vacc)

        # Simple average
        avg_test = np.mean(model_test_probs, axis=0)
        avg_val = np.mean(model_val_probs, axis=0)
        ens_all_preds["avg"].extend(np.argmax(avg_test, axis=1).tolist())

        # Weighted average
        w = np.array(model_val_accs)
        w = w / w.sum()
        w_test = sum(wi * ti for wi, ti in zip(w, model_test_probs))
        w_val = sum(wi * vi for wi, vi in zip(w, model_val_probs))
        ens_all_preds["weighted"].extend(np.argmax(w_test, axis=1).tolist())

        # Top-3
        top3_idx = np.argsort(model_val_accs)[-3:]
        t3_test = np.mean([model_test_probs[i] for i in top3_idx], axis=0)
        ens_all_preds["top3"].extend(np.argmax(t3_test, axis=1).tolist())

        # With threshold tuning on val
        for ens_name, val_p, test_p in [("avg_thr", avg_val, avg_test), ("weighted_thr", w_val, w_test)]:
            best_thr_val = accuracy_score(y_val, np.argmax(val_p, axis=1))
            best_thr = (0, 0, 0)
            for h_bias in np.arange(-0.03, 0.08, 0.01):
                for d_bias in np.arange(-0.10, 0.02, 0.01):
                    a_bias = -(h_bias + d_bias)
                    adj = val_p.copy()
                    adj[:, 0] += h_bias
                    adj[:, 1] += d_bias
                    adj[:, 2] += a_bias
                    vacc = accuracy_score(y_val, np.argmax(adj, axis=1))
                    if vacc > best_thr_val:
                        best_thr_val = vacc
                        best_thr = (h_bias, d_bias, a_bias)

            adj = test_p.copy()
            adj[:, 0] += best_thr[0]
            adj[:, 1] += best_thr[1]
            adj[:, 2] += best_thr[2]
            ens_all_preds[ens_name].extend(np.argmax(adj, axis=1).tolist())

        all_true.extend(y_test.values.tolist())
        fold_start += step
        fold += 1

    results = []
    for ens_name, preds in ens_all_preds.items():
        acc = accuracy_score(all_true, preds)
        label = f"Ensemble_{ens_name}"
        print(f"    {label:<35s} → {acc:.4f} ({len(all_true)} matches)")
        results.append((label, acc))

    return results


if __name__ == "__main__":
    run_pipeline()
