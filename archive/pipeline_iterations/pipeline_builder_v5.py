"""
Pipeline v5: Comprehensive feature engineering using ALL available data.
Uses multi-bookmaker odds, match stats, Asian handicap, over/under, etc.
"""
import pandas as pd
import numpy as np
from pipeline_builder import load_match_data, build_features
from pipeline_builder_v4 import (
    add_momentum_features, add_scoring_patterns,
    add_odds_derived_features, get_all_feature_columns
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings('ignore')


def add_market_consensus_features(df):
    """Use average/max market odds instead of single bookmaker."""
    df = df.copy()
    # Market consensus implied probabilities (more accurate than B365 alone)
    for prefix, col in [('avg', 'Avg'), ('max', 'Max')]:
        h, d, a = f'{col}H', f'{col}D', f'{col}A'
        if h in df.columns:
            inv_h = 1 / df[h]
            inv_d = 1 / df[d]
            inv_a = 1 / df[a]
            total = inv_h + inv_d + inv_a
            df[f'{prefix}_imp_home'] = inv_h / total
            df[f'{prefix}_imp_draw'] = inv_d / total
            df[f'{prefix}_imp_away'] = inv_a / total
            # Home advantage implied by market
            df[f'{prefix}_home_edge'] = df[f'{prefix}_imp_home'] - df[f'{prefix}_imp_away']
    return df


def add_overunder_features(df):
    """Over/under market as proxy for expected goals."""
    df = df.copy()
    if 'Avg>2.5' in df.columns and 'Avg<2.5' in df.columns:
        inv_over = 1 / df['Avg>2.5']
        inv_under = 1 / df['Avg<2.5']
        total = inv_over + inv_under
        df['ou_over_prob'] = inv_over / total
        df['ou_under_prob'] = inv_under / total
        # High scoring expectation → less likely draw
        df['ou_ratio'] = df['ou_over_prob'] / df['ou_under_prob'].clip(lower=0.01)
    return df


def add_asian_handicap_features(df):
    """Asian handicap reflects the sharpest market assessment."""
    df = df.copy()
    if 'AHh' in df.columns:
        df['ah_handicap'] = df['AHh']  # Negative = home favored
        if 'AvgAHH' in df.columns:
            inv_h = 1 / df['AvgAHH']
            inv_a = 1 / df['AvgAHA']
            total = inv_h + inv_a
            df['ah_home_prob'] = inv_h / total
            df['ah_balance'] = df['ah_home_prob'] - 0.5  # >0 means home favored
    return df


def add_rolling_match_stats(df, windows=(3, 5)):
    """Rolling match stats: shots, shots on target, corners, fouls, cards."""
    df = df.copy()
    stats = {
        'shots': ('HS', 'AS'),
        'sot': ('HST', 'AST'),
        'corners': ('HC', 'AC'),
        'fouls': ('HF', 'AF'),
        'yellows': ('HY', 'AY'),
    }

    teams = sorted(set(df['home_team'].unique()) | set(df['away_team'].unique()))

    for stat_name, (h_col, a_col) in stats.items():
        if h_col not in df.columns:
            continue
        # Build per-team rolling stats
        for_col = f'team_{stat_name}_for'
        against_col = f'team_{stat_name}_against'
        df[for_col] = np.nan
        df[against_col] = np.nan

        for team in teams:
            mask_h = df['home_team'] == team
            mask_a = df['away_team'] == team
            team_idx = df[mask_h | mask_a].index

            # Stats for this team (goals scored equivalent)
            stat_for = []
            stat_against = []
            for idx in team_idx:
                if df.loc[idx, 'home_team'] == team:
                    stat_for.append(df.loc[idx, h_col])
                    stat_against.append(df.loc[idx, a_col])
                else:
                    stat_for.append(df.loc[idx, a_col])
                    stat_against.append(df.loc[idx, h_col])

            for w in windows:
                roll_for = pd.Series(stat_for).shift(1).rolling(w, min_periods=1).mean()
                roll_against = pd.Series(stat_against).shift(1).rolling(w, min_periods=1).mean()
                for i, idx in enumerate(team_idx):
                    if df.loc[idx, 'home_team'] == team:
                        df.loc[idx, f'home_{stat_name}_for_r{w}'] = roll_for.iloc[i]
                        df.loc[idx, f'home_{stat_name}_against_r{w}'] = roll_against.iloc[i]
                    else:
                        df.loc[idx, f'away_{stat_name}_for_r{w}'] = roll_for.iloc[i]
                        df.loc[idx, f'away_{stat_name}_against_r{w}'] = roll_against.iloc[i]

        # Drop temp columns
        df.drop(columns=[for_col, against_col], inplace=True, errors='ignore')

    # Shot accuracy (SOT/Shots ratio)
    for w in windows:
        for side in ['home', 'away']:
            sot = df[f'{side}_sot_for_r{w}']
            shots = df[f'{side}_shots_for_r{w}']
            df[f'{side}_shot_accuracy_r{w}'] = (sot / shots.clip(lower=0.1))

    return df


def add_odds_movement_features(df):
    """Features from closing vs opening odds (line movement)."""
    df = df.copy()
    # Closing odds = odds at kickoff  (B365CH, B365CD, B365CA)
    # Opening odds = B365H, B365D, B365A
    if 'B365CH' in df.columns and 'B365H' in df.columns:
        # Odds drift: closing - opening (negative = odds shortened = money came in)
        df['drift_home'] = df['B365CH'] - df['B365H']
        df['drift_draw'] = df['B365CD'] - df['B365D']
        df['drift_away'] = df['B365CA'] - df['B365A']
        # Significant drift indicator
        df['home_steamed'] = (df['drift_home'] < -0.1).astype(float)
        df['away_steamed'] = (df['drift_away'] < -0.1).astype(float)
    return df


def add_market_disagreement(df):
    """How much bookmakers disagree — high disagreement = uncertain match."""
    df = df.copy()
    if 'MaxH' in df.columns and 'AvgH' in df.columns:
        # Range relative to average
        df['market_spread_home'] = (df['MaxH'] - df['AvgH']) / df['AvgH']
        df['market_spread_draw'] = (df['MaxD'] - df['AvgD']) / df['AvgD']
        df['market_spread_away'] = (df['MaxA'] - df['AvgA']) / df['AvgA']
        # Total market uncertainty
        df['market_uncertainty'] = (df['market_spread_home'] +
                                     df['market_spread_draw'] +
                                     df['market_spread_away'])
    return df


def add_halfterm_patterns(df, windows=(5,)):
    """Rolling half-time scoring patterns."""
    df = df.copy()
    if 'HTHG' not in df.columns:
        return df

    teams = sorted(set(df['home_team'].unique()) | set(df['away_team'].unique()))
    for team in teams:
        mask_h = df['home_team'] == team
        mask_a = df['away_team'] == team
        team_idx = df[mask_h | mask_a].index

        ht_for = []
        for idx in team_idx:
            if df.loc[idx, 'home_team'] == team:
                ht_for.append(df.loc[idx, 'HTHG'])
            else:
                ht_for.append(df.loc[idx, 'HTAG'])

        for w in windows:
            roll = pd.Series(ht_for).shift(1).rolling(w, min_periods=1).mean()
            for i, idx in enumerate(team_idx):
                if df.loc[idx, 'home_team'] == team:
                    df.loc[idx, f'home_ht_goals_r{w}'] = roll.iloc[i]
                else:
                    df.loc[idx, f'away_ht_goals_r{w}'] = roll.iloc[i]
    return df


def get_v5_feature_columns(df):
    """Get all feature columns including v5 additions."""
    base = get_all_feature_columns(df)
    v5_patterns = [
        'avg_imp_', 'max_imp_', 'avg_home_edge', 'max_home_edge',
        'ou_', 'ah_', 'market_spread_', 'market_uncertainty',
        'drift_', 'steamed',
        '_shots_', '_sot_', '_corners_', '_fouls_', '_yellows_',
        '_shot_accuracy_', '_ht_goals_',
    ]
    v5_cols = [c for c in df.columns if any(p in c for p in v5_patterns)]
    all_cols = list(set(base + v5_cols))
    # Keep only numeric columns that exist
    return [c for c in all_cols if c in df.columns and df[c].dtype in ['float64', 'int64', 'float32', 'int32']]


# ── Build data ───────────────────────────────────────────────
print("Building features...")
df = load_match_data()
df = build_features(df)
df = add_momentum_features(df)
df = add_scoring_patterns(df)
df = add_odds_derived_features(df)

# V5 new features
print("  Adding market consensus features...")
df = add_market_consensus_features(df)
print("  Adding over/under features...")
df = add_overunder_features(df)
print("  Adding Asian handicap features...")
df = add_asian_handicap_features(df)
print("  Adding rolling match stats (shots, corners, etc.)...")
df = add_rolling_match_stats(df, windows=(3, 5))
print("  Adding odds movement features...")
df = add_odds_movement_features(df)
print("  Adding market disagreement features...")
df = add_market_disagreement(df)
print("  Adding half-time patterns...")
df = add_halfterm_patterns(df)

all_feats = get_v5_feature_columns(df)
subset = df.dropna(subset=['result']).copy()
n = len(subset)
print(f"\nTotal matches: {n}, Features: {len(all_feats)}")

# ── Configs ──────────────────────────────────────────────────
CONFIGS = [
    (12, 0.05), (12, 0.1), (12, 0.3),
    (14, 0.1), (14, 0.3),
    (16, 0.1), (16, 0.3), (16, 0.5),
    (18, 0.3), (20, 0.3), (20, 0.5),
    (24, 0.05), (24, 0.3), (24, 0.5), (24, 1.0),
    (28, 0.3), (32, 0.3), (32, 0.5),
    (40, 0.3), (48, 0.3),  # Wider feature sets for v5
    (56, 0.3), (64, 0.1),  # Even wider
]


# ── Walk-forward engine ──────────────────────────────────────
def walk_forward(strategy_fn, step=38, val_size=38, min_train=380):
    all_true, all_preds = [], []
    fold_start = min_train
    while fold_start + val_size + step <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + step

        X_all = subset[all_feats].copy()
        y_all = subset['result']
        X_tr = X_all.iloc[:train_end]
        y_tr = y_all.iloc[:train_end]
        X_v = X_all.iloc[fold_start:val_end]
        y_v = y_all.iloc[fold_start:val_end]
        X_te = X_all.iloc[val_end:test_end]
        y_te = y_all.iloc[val_end:test_end]

        med = X_tr.median()
        X_tr = X_tr.fillna(med)
        X_v = X_v.fillna(med)
        X_te = X_te.fillna(med)

        mi = mutual_info_classif(X_tr, y_tr, random_state=42)
        mi_rank = pd.Series(mi, index=all_feats).sort_values(ascending=False)

        preds = strategy_fn(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank)
        all_preds.extend(preds)
        all_true.extend(y_te.values.tolist())
        fold_start += step

    return accuracy_score(all_true, all_preds), len(all_true), all_true, all_preds


# ── Strategies ───────────────────────────────────────────────
def strategy_dynamic_topN(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    pool_v, pool_t, pool_accs = [], [], []
    for k, C in CONFIGS:
        k = min(k, len(all_feats))
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xvs = sc.transform(X_v[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        pool_v.append(lr.predict_proba(Xvs))
        pool_t.append(lr.predict_proba(Xtes))
        pool_accs.append(accuracy_score(y_v, lr.predict(Xvs)))

    sorted_idx = np.argsort(pool_accs)[::-1]
    best_acc, best_preds = 0, None
    for nm in range(2, min(10, len(CONFIGS))):
        idx = sorted_idx[:nm]
        avg_v = np.mean([pool_v[i] for i in idx], axis=0)
        avg_t = np.mean([pool_t[i] for i in idx], axis=0)
        vacc = accuracy_score(y_v, np.argmax(avg_v, axis=1))
        if vacc > best_acc:
            best_acc = vacc
            best_preds = np.argmax(avg_t, axis=1)
    return best_preds.tolist()


def strategy_dynamic_draw(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    pool_v, pool_t, pool_accs = [], [], []
    for k, C in CONFIGS:
        k = min(k, len(all_feats))
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xvs = sc.transform(X_v[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        pool_v.append(lr.predict_proba(Xvs))
        pool_t.append(lr.predict_proba(Xtes))
        pool_accs.append(accuracy_score(y_v, lr.predict(Xvs)))

    sorted_idx = np.argsort(pool_accs)[::-1]
    best_vacc, best_preds = 0, None
    for nm in range(2, 8):
        idx = sorted_idx[:nm]
        avg_v = np.mean([pool_v[i] for i in idx], axis=0)
        avg_t = np.mean([pool_t[i] for i in idx], axis=0)
        for mthr in [0.0, 0.005, 0.01, 0.015, 0.02]:
            preds_v = []
            for p in avg_v:
                sp = np.sort(p)[::-1]
                preds_v.append(1 if sp[0] - sp[1] < mthr else np.argmax(p))
            vacc = accuracy_score(y_v, preds_v)
            if vacc > best_vacc:
                best_vacc = vacc
                preds_t = []
                for p in avg_t:
                    sp = np.sort(p)[::-1]
                    preds_t.append(1 if sp[0] - sp[1] < mthr else np.argmax(p))
                best_preds = preds_t
    return best_preds


def strategy_fixed3(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    probs = []
    for k, C in [(12, 0.3), (16, 0.3), (24, 0.3)]:
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        probs.append(lr.predict_proba(Xtes))
    return np.argmax(np.mean(probs, axis=0), axis=1).tolist()


def strategy_wide_features(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    """Use wider feature sets now that we have more features."""
    pool_v, pool_t, pool_accs = [], [], []
    wide_configs = [
        (32, 0.1), (32, 0.3), (40, 0.1), (40, 0.3),
        (48, 0.1), (48, 0.3), (56, 0.1), (56, 0.3),
        (64, 0.1), (64, 0.3),
    ]
    for k, C in wide_configs:
        k = min(k, len(all_feats))
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xvs = sc.transform(X_v[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        pool_v.append(lr.predict_proba(Xvs))
        pool_t.append(lr.predict_proba(Xtes))
        pool_accs.append(accuracy_score(y_v, lr.predict(Xvs)))

    sorted_idx = np.argsort(pool_accs)[::-1]
    best_acc, best_preds = 0, None
    for nm in range(2, 6):
        idx = sorted_idx[:nm]
        avg_v = np.mean([pool_v[i] for i in idx], axis=0)
        avg_t = np.mean([pool_t[i] for i in idx], axis=0)
        vacc = accuracy_score(y_v, np.argmax(avg_v, axis=1))
        if vacc > best_acc:
            best_acc = vacc
            best_preds = np.argmax(avg_t, axis=1)
    return best_preds.tolist()


def strategy_mixed_width(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    """Mix narrow and wide feature models."""
    pool_v, pool_t, pool_accs = [], [], []
    configs = [
        (12, 0.3), (16, 0.3), (24, 0.3),  # narrow
        (32, 0.3), (40, 0.3), (48, 0.3),  # medium
        (56, 0.1), (64, 0.1),  # wide
    ]
    for k, C in configs:
        k = min(k, len(all_feats))
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xvs = sc.transform(X_v[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        pool_v.append(lr.predict_proba(Xvs))
        pool_t.append(lr.predict_proba(Xtes))
        pool_accs.append(accuracy_score(y_v, lr.predict(Xvs)))

    sorted_idx = np.argsort(pool_accs)[::-1]
    best_acc, best_preds = 0, None
    for nm in range(2, 7):
        idx = sorted_idx[:nm]
        avg_v = np.mean([pool_v[i] for i in idx], axis=0)
        avg_t = np.mean([pool_t[i] for i in idx], axis=0)
        vacc = accuracy_score(y_v, np.argmax(avg_v, axis=1))
        if vacc > best_acc:
            best_acc = vacc
            best_preds = np.argmax(avg_t, axis=1)
    return best_preds.tolist()


# ── Odds baseline ────────────────────────────────────────────
def odds_baseline():
    all_true, all_preds = [], []
    fold_start = 380
    while fold_start + 76 <= n:
        val_end = fold_start + 38
        test_end = val_end + 38
        for i in range(val_end, test_end):
            row = subset.iloc[i]
            probs = [row.get('avg_imp_home', 0), row.get('avg_imp_draw', 0), row.get('avg_imp_away', 0)]
            if sum(probs) == 0:
                probs = [row.get('HomeImpliedProb', 0), row.get('DrawImpliedProb', 0), row.get('AwayImpliedProb', 0)]
            all_preds.append(np.argmax(probs))
            all_true.append(int(row['result']))
        fold_start += 38
    return accuracy_score(all_true, all_preds), len(all_true)


# ── Run all ──────────────────────────────────────────────────
print("\n" + "=" * 60)
ob_acc, ob_n = odds_baseline()
print(f"Odds baseline (AvgH/D/A): {ob_acc:.4f} ({ob_n} matches)")
print("=" * 60)

strategies = [
    ("Fixed_LR3", strategy_fixed3),
    ("Dynamic_TopN", strategy_dynamic_topN),
    ("Dynamic_Draw", strategy_dynamic_draw),
    ("Wide_Features", strategy_wide_features),
    ("Mixed_Width", strategy_mixed_width),
]

print(f"\n{'Strategy':<25} {'Accuracy':>8} {'vs Odds':>8} {'Matches':>8}")
print("-" * 55)
best_acc, best_name = 0, ""
best_true, best_pred = None, None
for name, fn in strategies:
    acc, nm, yt, yp = walk_forward(fn)
    diff = acc - ob_acc
    marker = " ***" if acc >= 0.58 else (" **" if acc >= 0.56 else (" *" if acc >= 0.55 else ""))
    print(f"{name:<25} {acc:>8.4f} {diff:>+8.4f} {nm:>8}{marker}")
    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_true = yt
        best_pred = yp

print(f"\nBest: {best_name} = {best_acc:.4f} (vs odds {ob_acc:.4f}, +{best_acc-ob_acc:.4f})")
print(f"\nClassification report ({best_name}):")
print(classification_report(best_true, best_pred, target_names=['Home', 'Draw', 'Away']))

# Print top MI features from last fold for insight
print("\nTop 30 features (last fold MI):")
X_last = subset[all_feats].iloc[:n-76].copy()
y_last = subset['result'].iloc[:n-76]
X_last = X_last.fillna(X_last.median())
mi = mutual_info_classif(X_last, y_last, random_state=42)
mi_df = pd.Series(mi, index=all_feats).sort_values(ascending=False)
for i, (feat, score) in enumerate(mi_df.head(30).items()):
    print(f"  {i+1:2d}. {feat:40s} {score:.4f}")
