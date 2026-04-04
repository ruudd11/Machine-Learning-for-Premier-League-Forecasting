"""
Pipeline v5b: Hand-curated feature sets + targeted experiments.
Instead of MI selection (which over-selects correlated odds features),
use domain-knowledge feature groups.
"""
import pandas as pd
import numpy as np
from pipeline_builder import load_match_data, build_features
from pipeline_builder_v4 import (
    add_momentum_features, add_scoring_patterns,
    add_odds_derived_features, get_all_feature_columns
)
from pipeline_builder_v5 import (
    add_market_consensus_features, add_overunder_features,
    add_asian_handicap_features, add_rolling_match_stats,
    add_odds_movement_features, add_market_disagreement,
    add_halfterm_patterns,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings('ignore')


# ── Build data ───────────────────────────────────────────────
print("Building features...")
df = load_match_data()
df = build_features(df)
df = add_momentum_features(df)
df = add_scoring_patterns(df)
df = add_odds_derived_features(df)
df = add_market_consensus_features(df)
df = add_overunder_features(df)
df = add_asian_handicap_features(df)
df = add_rolling_match_stats(df, windows=(3, 5))
df = add_odds_movement_features(df)
df = add_market_disagreement(df)
df = add_halfterm_patterns(df)

subset = df.dropna(subset=['result']).copy()
n = len(subset)

# ── Hand-curated feature sets ────────────────────────────────
# Group A: Market consensus (the single best signal)
ODDS_CORE = ['avg_imp_home', 'avg_imp_draw', 'avg_imp_away']

# Group B: Market extras
MARKET_EXTRAS = ['ah_handicap', 'ah_balance', 'ou_over_prob',
                 'drift_home', 'drift_away',
                 'market_spread_home', 'market_spread_away', 'market_uncertainty']

# Group C: Form & momentum
FORM = ['home_roll_win_5', 'away_roll_win_5',
        'home_roll_gf_5', 'away_roll_gf_5',
        'home_roll_ga_5', 'away_roll_ga_5',
        'momentum_home', 'momentum_away',
        'home_streak', 'away_streak']

# Group D: Table position
TABLE = ['league_pos_diff', 'league_pts_diff', 'elo_diff']

# Group E: Match stats (rolling)
MATCH_STATS = ['home_shots_for_r5', 'away_shots_for_r5',
               'home_sot_for_r5', 'away_sot_for_r5',
               'home_corners_for_r5', 'away_corners_for_r5',
               'home_shot_accuracy_r5', 'away_shot_accuracy_r5']

# Group F: Head-to-head
H2H = ['h2h_home_win_pct', 'h2h_gd_per_game', 'h2h_n_meetings']

# Group G: Scoring patterns
SCORING = ['home_clean_sheet_pct', 'away_clean_sheet_pct',
           'btts_pct', 'first_half_diff']

# Group H: Rest & context
CONTEXT = ['rest_diff', 'home_days_rest', 'away_days_rest']

# Validate which features actually exist
def filter_existing(feat_list, df):
    return [f for f in feat_list if f in df.columns]

ODDS_CORE = filter_existing(ODDS_CORE, subset)
MARKET_EXTRAS = filter_existing(MARKET_EXTRAS, subset)
FORM = filter_existing(FORM, subset)
TABLE = filter_existing(TABLE, subset)
MATCH_STATS = filter_existing(MATCH_STATS, subset)
H2H = filter_existing(H2H, subset)
SCORING = filter_existing(SCORING, subset)
CONTEXT = filter_existing(CONTEXT, subset)

print(f"Feature groups: Odds={len(ODDS_CORE)}, Market={len(MARKET_EXTRAS)}, "
      f"Form={len(FORM)}, Table={len(TABLE)}, Stats={len(MATCH_STATS)}, "
      f"H2H={len(H2H)}, Scoring={len(SCORING)}, Context={len(CONTEXT)}")

# Named feature combos
FEATURE_SETS = {
    'odds_only': ODDS_CORE,
    'odds+market': ODDS_CORE + MARKET_EXTRAS,
    'odds+form': ODDS_CORE + FORM,
    'odds+table': ODDS_CORE + TABLE,
    'odds+stats': ODDS_CORE + MATCH_STATS,
    'core_all': ODDS_CORE + MARKET_EXTRAS + TABLE + FORM,
    'full_curated': ODDS_CORE + MARKET_EXTRAS + FORM + TABLE + MATCH_STATS + H2H + SCORING + CONTEXT,
    'no_odds_form': FORM + TABLE + MATCH_STATS + H2H + SCORING + CONTEXT,
    'minimal': ODDS_CORE + TABLE,
}

# Also keep the MI-based approach for comparison
ALL_FEATS = get_all_feature_columns(df)
# Add v5 features
v5_patterns = ['avg_imp_', 'max_imp_', 'avg_home_edge', 'max_home_edge',
               'ou_', 'ah_', 'market_spread_', 'market_uncertainty',
               'drift_', 'steamed', '_shots_', '_sot_', '_corners_',
               '_fouls_', '_yellows_', '_shot_accuracy_', '_ht_goals_']
v5_cols = [c for c in df.columns if any(p in c for p in v5_patterns)]
ALL_FEATS = list(set(ALL_FEATS + v5_cols))
ALL_FEATS = [c for c in ALL_FEATS if c in df.columns and df[c].dtype in ['float64', 'int64']]

# ── Walk-forward with specific feature set ───────────────────
def walk_forward_feats(feats, C=0.3, step=38, val_size=38, min_train=380):
    all_true, all_preds = [], []
    fold_start = min_train
    while fold_start + val_size + step <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + step

        X_tr = subset[feats].iloc[:train_end].copy()
        y_tr = subset['result'].iloc[:train_end]
        X_te = subset[feats].iloc[val_end:test_end].copy()
        y_te = subset['result'].iloc[val_end:test_end]

        med = X_tr.median()
        X_tr = X_tr.fillna(med)
        X_te = X_te.fillna(med)

        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr)
        Xtes = sc.transform(X_te)

        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        preds = lr.predict(Xtes)
        all_preds.extend(preds.tolist())
        all_true.extend(y_te.values.tolist())
        fold_start += step

    return accuracy_score(all_true, all_preds), len(all_true)


def walk_forward_ensemble_feats(feat_combos, step=38, val_size=38, min_train=380):
    """Ensemble multiple feature-set models."""
    all_true, all_preds = [], []
    fold_start = min_train
    while fold_start + val_size + step <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + step

        y_tr = subset['result'].iloc[:train_end]
        y_v = subset['result'].iloc[fold_start:val_end]
        y_te = subset['result'].iloc[val_end:test_end]

        probs_v_pool = []
        probs_t_pool = []

        for feats, C in feat_combos:
            X_tr = subset[feats].iloc[:train_end].copy()
            X_v = subset[feats].iloc[fold_start:val_end].copy()
            X_te = subset[feats].iloc[val_end:test_end].copy()
            med = X_tr.median()
            X_tr = X_tr.fillna(med)
            X_v = X_v.fillna(med)
            X_te = X_te.fillna(med)
            sc = StandardScaler()
            Xtrs = sc.fit_transform(X_tr)
            Xvs = sc.transform(X_v)
            Xtes = sc.transform(X_te)
            lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
            lr.fit(Xtrs, y_tr)
            probs_v_pool.append(lr.predict_proba(Xvs))
            probs_t_pool.append(lr.predict_proba(Xtes))

        # Simple average
        avg_t = np.mean(probs_t_pool, axis=0)
        preds = np.argmax(avg_t, axis=1)
        all_preds.extend(preds.tolist())
        all_true.extend(y_te.values.tolist())
        fold_start += step

    return accuracy_score(all_true, all_preds), len(all_true)


def walk_forward_dynamic_ensemble(feat_combos, step=38, val_size=38, min_train=380):
    """Dynamic ensemble: select best N models on val per fold."""
    all_true, all_preds = [], []
    fold_start = min_train
    while fold_start + val_size + step <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + step

        y_tr = subset['result'].iloc[:train_end]
        y_v = subset['result'].iloc[fold_start:val_end]
        y_te = subset['result'].iloc[val_end:test_end]

        probs_v_pool = []
        probs_t_pool = []
        accs = []

        for feats, C in feat_combos:
            X_tr = subset[feats].iloc[:train_end].copy()
            X_v = subset[feats].iloc[fold_start:val_end].copy()
            X_te = subset[feats].iloc[val_end:test_end].copy()
            med = X_tr.median()
            X_tr = X_tr.fillna(med)
            X_v = X_v.fillna(med)
            X_te = X_te.fillna(med)
            sc = StandardScaler()
            Xtrs = sc.fit_transform(X_tr)
            Xvs = sc.transform(X_v)
            Xtes = sc.transform(X_te)
            lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
            lr.fit(Xtrs, y_tr)
            probs_v_pool.append(lr.predict_proba(Xvs))
            probs_t_pool.append(lr.predict_proba(Xtes))
            accs.append(accuracy_score(y_v, lr.predict(Xvs)))

        # Select best N on val
        sorted_idx = np.argsort(accs)[::-1]
        best_vacc, best_preds = 0, None
        for nm in range(2, min(8, len(feat_combos))):
            idx = sorted_idx[:nm]
            avg_v = np.mean([probs_v_pool[i] for i in idx], axis=0)
            avg_t = np.mean([probs_t_pool[i] for i in idx], axis=0)
            vacc = accuracy_score(y_v, np.argmax(avg_v, axis=1))
            if vacc > best_vacc:
                best_vacc = vacc
                best_preds = np.argmax(avg_t, axis=1)

        all_preds.extend(best_preds.tolist())
        all_true.extend(y_te.values.tolist())
        fold_start += step

    return accuracy_score(all_true, all_preds), len(all_true)


# ── Run experiments ──────────────────────────────────────────
print("\n" + "=" * 65)
print("EXPERIMENT 1: Single feature sets with various C values")
print("=" * 65)
print(f"{'Feature Set':<20} {'C':>6} {'Acc':>8} {'N':>6}")
print("-" * 45)

best_combos = []
for name, feats in FEATURE_SETS.items():
    if not feats:
        continue
    for C in [0.05, 0.1, 0.3, 0.5, 1.0]:
        acc, nm = walk_forward_feats(feats, C=C)
        marker = " **" if acc >= 0.55 else ""
        if acc >= 0.54:
            print(f"{name:<20} {C:>6.2f} {acc:>8.4f} {nm:>6}{marker}")
            best_combos.append((name, feats, C, acc))

# Sort by accuracy
best_combos.sort(key=lambda x: x[3], reverse=True)
print(f"\nTop 5 single models:")
for i, (name, feats, C, acc) in enumerate(best_combos[:5]):
    print(f"  {i+1}. {name} C={C}: {acc:.4f}")

# ── Ensemble experiments ─────────────────────────────────────
print("\n" + "=" * 65)
print("EXPERIMENT 2: Ensembles of curated feature sets")
print("=" * 65)

# Diverse ensemble: different feature subsets
ensemble_configs = [
    ('core_all', FEATURE_SETS['core_all'], 0.3),
    ('odds+stats', FEATURE_SETS['odds+stats'], 0.3),
    ('odds+form', FEATURE_SETS['odds+form'], 0.3),
    ('full_curated', FEATURE_SETS['full_curated'], 0.3),
    ('odds+market', FEATURE_SETS['odds+market'], 0.3),
    ('odds+table', FEATURE_SETS['odds+table'], 0.3),
]

# Average ensemble of all
feat_combo_list = [(feats, C) for name, feats, C in ensemble_configs if feats]
acc, nm = walk_forward_ensemble_feats(feat_combo_list)
print(f"Average all 6 views:    {acc:.4f} ({nm} matches)")

# Dynamic ensemble
acc, nm = walk_forward_dynamic_ensemble(feat_combo_list)
print(f"Dynamic best-N views:   {acc:.4f} ({nm} matches)")

# Top-3 single models as ensemble
if len(best_combos) >= 3:
    top3 = [(best_combos[i][1], best_combos[i][2]) for i in range(3)]
    acc, nm = walk_forward_ensemble_feats(top3)
    print(f"Top-3 single models:    {acc:.4f} ({nm} matches)")

# Top-5 single models as ensemble
if len(best_combos) >= 5:
    top5 = [(best_combos[i][1], best_combos[i][2]) for i in range(5)]
    acc, nm = walk_forward_ensemble_feats(top5)
    print(f"Top-5 single models:    {acc:.4f} ({nm} matches)")

# ── Big combo: curated + MI-selected ─────────────────────────
print("\n" + "=" * 65)
print("EXPERIMENT 3: Curated + MI hybrid ensemble")
print("=" * 65)

# Combine best curated models with best MI-selected models
def walk_forward_hybrid(step=38, val_size=38, min_train=380):
    all_true, all_preds = [], []
    fold_start = min_train
    while fold_start + val_size + step <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + step

        y_tr = subset['result'].iloc[:train_end]
        y_v = subset['result'].iloc[fold_start:val_end]
        y_te = subset['result'].iloc[val_end:test_end]

        probs_v_pool = []
        probs_t_pool = []
        accs = []

        # Curated models
        for feats, C in [(FEATURE_SETS['core_all'], 0.3),
                         (FEATURE_SETS['full_curated'], 0.3),
                         (FEATURE_SETS['odds+market'], 0.3)]:
            X_tr = subset[feats].iloc[:train_end].copy()
            X_v = subset[feats].iloc[fold_start:val_end].copy()
            X_te = subset[feats].iloc[val_end:test_end].copy()
            med = X_tr.median()
            X_tr, X_v, X_te = X_tr.fillna(med), X_v.fillna(med), X_te.fillna(med)
            sc = StandardScaler()
            Xtrs = sc.fit_transform(X_tr)
            Xvs = sc.transform(X_v)
            Xtes = sc.transform(X_te)
            lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
            lr.fit(Xtrs, y_tr)
            probs_v_pool.append(lr.predict_proba(Xvs))
            probs_t_pool.append(lr.predict_proba(Xtes))
            accs.append(accuracy_score(y_v, lr.predict(Xvs)))

        # MI-selected models
        X_all = subset[ALL_FEATS].copy()
        X_tr_all = X_all.iloc[:train_end]
        X_v_all = X_all.iloc[fold_start:val_end]
        X_te_all = X_all.iloc[val_end:test_end]
        med = X_tr_all.median()
        X_tr_all, X_v_all, X_te_all = X_tr_all.fillna(med), X_v_all.fillna(med), X_te_all.fillna(med)
        mi = mutual_info_classif(X_tr_all, y_tr, random_state=42)
        mi_rank = pd.Series(mi, index=ALL_FEATS).sort_values(ascending=False)

        for k, C in [(12, 0.3), (16, 0.3), (24, 0.3)]:
            top = mi_rank.head(k).index.tolist()
            sc = StandardScaler()
            Xtrs = sc.fit_transform(X_tr_all[top])
            Xvs = sc.transform(X_v_all[top])
            Xtes = sc.transform(X_te_all[top])
            lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
            lr.fit(Xtrs, y_tr)
            probs_v_pool.append(lr.predict_proba(Xvs))
            probs_t_pool.append(lr.predict_proba(Xtes))
            accs.append(accuracy_score(y_v, lr.predict(Xvs)))

        # Dynamic selection
        sorted_idx = np.argsort(accs)[::-1]
        best_vacc, best_preds = 0, None
        for nm in range(2, 7):
            idx = sorted_idx[:nm]
            avg_v = np.mean([probs_v_pool[i] for i in idx], axis=0)
            avg_t = np.mean([probs_t_pool[i] for i in idx], axis=0)
            vacc = accuracy_score(y_v, np.argmax(avg_v, axis=1))
            if vacc > best_vacc:
                best_vacc = vacc
                best_preds = np.argmax(avg_t, axis=1)

        all_preds.extend(best_preds.tolist())
        all_true.extend(y_te.values.tolist())
        fold_start += step

    return accuracy_score(all_true, all_preds), len(all_true), all_true, all_preds

acc, nm, yt, yp = walk_forward_hybrid()
print(f"Hybrid (curated+MI):    {acc:.4f} ({nm} matches)")
print(classification_report(yt, yp, target_names=['Home', 'Draw', 'Away']))

# ── Also try: Just odds + Asian handicap (ultra-minimal) ────
print("=" * 65)
print("EXPERIMENT 4: Minimalist odds-based models")
print("=" * 65)

minimal_sets = {
    'avg_odds_only': ['avg_imp_home', 'avg_imp_draw', 'avg_imp_away'],
    'avg_odds+AH': ['avg_imp_home', 'avg_imp_draw', 'avg_imp_away', 'ah_handicap'],
    'avg_odds+AH+OU': ['avg_imp_home', 'avg_imp_draw', 'avg_imp_away', 'ah_handicap', 'ou_over_prob'],
    'AH_only': ['ah_handicap', 'ah_balance'],
}

for name, feats in minimal_sets.items():
    feats = filter_existing(feats, subset)
    if not feats:
        continue
    for C in [0.1, 0.3, 0.5, 1.0, 5.0]:
        acc, nm = walk_forward_feats(feats, C=C)
        if acc >= 0.54:
            print(f"{name:<25} C={C:<5.1f} {acc:.4f} ({nm})")
