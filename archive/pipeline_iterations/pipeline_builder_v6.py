"""
Pipeline v6: Integrate player-level features into the best-performing pipeline.
Evaluates on walk-forward CV to measure honest impact of player data.
"""
import pandas as pd
import numpy as np
from pipeline_builder import load_match_data, build_features
from pipeline_builder_v4 import (
    add_momentum_features, add_scoring_patterns,
    add_odds_derived_features, get_all_feature_columns,
)
from player_features import add_player_features, get_player_feature_columns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings("ignore")

# ── Build full feature set ───────────────────────────────────
print("Building features...")
df = load_match_data()
df = build_features(df)
df = add_momentum_features(df)
df = add_scoring_patterns(df)
df = add_odds_derived_features(df)
print("Adding player features...")
df = add_player_features(df)

base_feats = get_all_feature_columns(df)
player_feats = get_player_feature_columns(df)
all_feats = base_feats + [c for c in player_feats if c not in base_feats]

subset = df.dropna(subset=["result"]).copy()
n = len(subset)

print(f"\nTotal matches: {n}")
print(f"Base features: {len(base_feats)}")
print(f"Player features: {len(player_feats)}")
print(f"Combined features: {len(all_feats)}")

# ── Walk-forward engine ──────────────────────────────────────
CONFIGS_LR = [
    (12, 0.3), (16, 0.3), (24, 0.3),  # proven configs
    (12, 0.05), (16, 0.05), (24, 0.05),
    (20, 0.3), (28, 0.3), (32, 0.3),
    (20, 0.1), (24, 0.1), (32, 0.1),
    # Wider sets that can pick up player features
    (40, 0.3), (48, 0.3), (56, 0.1), (64, 0.1),
]


def walk_forward(feat_list, strategy_fn, step=38, val_size=38, min_train=380):
    all_true, all_preds = [], []
    fold_start = min_train
    while fold_start + val_size + step <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + step

        X_all = subset[feat_list].copy()
        y_all = subset["result"]
        X_tr = X_all.iloc[:train_end]
        y_tr = y_all.iloc[:train_end]
        X_v = X_all.iloc[fold_start:val_end]
        y_v = y_all.iloc[fold_start:val_end]
        X_te = X_all.iloc[val_end:test_end]
        y_te = y_all.iloc[val_end:test_end]

        med = X_tr.median()
        med = med.fillna(0)  # all-NaN columns (early folds) get 0
        X_tr = X_tr.fillna(med)
        X_v = X_v.fillna(med)
        X_te = X_te.fillna(med)

        # Drop constant columns (all-NaN filled to 0) for MI
        var_mask = X_tr.std() > 1e-10
        feat_active = [f for f, v in zip(feat_list, var_mask) if v]
        if len(feat_active) < 5:
            fold_start += step
            continue

        mi = mutual_info_classif(X_tr[feat_active], y_tr, random_state=42)
        mi_rank = pd.Series(mi, index=feat_active).sort_values(ascending=False)

        preds = strategy_fn(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank)
        all_preds.extend(preds)
        all_true.extend(y_te.values.tolist())
        fold_start += step

    if len(all_true) == 0:
        return 0, 0, [], []
    return accuracy_score(all_true, all_preds), len(all_true), all_true, all_preds


def strategy_fixed3(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    """Fixed top-3 LR ensemble (baseline)."""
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


def strategy_dynamic(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    """Dynamic top-N selection from wider config pool."""
    pool_v, pool_t, pool_accs = [], [], []
    for k, C in CONFIGS_LR:
        k = min(k, len(mi_rank))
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
    for nm in range(2, min(10, len(CONFIGS_LR))):
        idx = sorted_idx[:nm]
        avg_v = np.mean([pool_v[i] for i in idx], axis=0)
        avg_t = np.mean([pool_t[i] for i in idx], axis=0)
        vacc = accuracy_score(y_v, np.argmax(avg_v, axis=1))
        if vacc > best_acc:
            best_acc = vacc
            best_preds = np.argmax(avg_t, axis=1)
    return best_preds.tolist()


# ── Experiments ──────────────────────────────────────────────
print("\n" + "=" * 65)
print("EXPERIMENT 1: Base features only (baseline)")
print("=" * 65)

acc_base_f3, n_base, _, _ = walk_forward(base_feats, strategy_fixed3)
acc_base_dyn, _, _, _ = walk_forward(base_feats, strategy_dynamic)
print(f"  Fixed-3 LR (base):    {acc_base_f3:.4f} ({n_base} matches)")
print(f"  Dynamic LR (base):    {acc_base_dyn:.4f}")

print("\n" + "=" * 65)
print("EXPERIMENT 2: Base + Player features")
print("=" * 65)

acc_all_f3, n_all, _, _ = walk_forward(all_feats, strategy_fixed3)
acc_all_dyn, _, yt_dyn, yp_dyn = walk_forward(all_feats, strategy_dynamic)
print(f"  Fixed-3 LR (all):     {acc_all_f3:.4f} ({n_all} matches)")
print(f"  Dynamic LR (all):     {acc_all_dyn:.4f}")

print("\n" + "=" * 65)
print("EXPERIMENT 3: Player features only (no odds)")
print("=" * 65)

# Player + non-betting features only
non_betting = [c for c in all_feats if "prob_" not in c and "odds_" not in c
               and "asian" not in c.lower() and "handicap" not in c.lower()
               and c != "avg_prob_over25" and c != "avg_prob_under25"]
if len(non_betting) > 10:
    acc_nobet, n_nobet, _, _ = walk_forward(non_betting, strategy_dynamic)
    print(f"  Dynamic LR (no odds): {acc_nobet:.4f} ({n_nobet} matches)")

# Player features only
if len(player_feats) > 5:
    acc_player, n_player, _, _ = walk_forward(player_feats, strategy_dynamic)
    print(f"  Dynamic LR (players): {acc_player:.4f} ({n_player} matches)")

print("\n" + "=" * 65)
print("EXPERIMENT 4: Restricted to seasons with player data (2425+2526)")
print("=" * 65)

# Filter to seasons 2425 and 2526 only, where player data exists
mask_recent = subset["season"].isin([2425, 2526])
recent_indices = subset[mask_recent].index
recent_start = recent_indices[0]
recent_pos = subset.index.get_loc(recent_start)

# Walk-forward starting from where player data begins
min_train_for_recent = recent_pos  # use all prior matches as training

# Simpler: just run walk-forward but starting from after player data kicks in
def walk_forward_recent(feat_list, strategy_fn, step=38, val_size=38):
    """Walk-forward starting from season 2425 (where player data begins)."""
    all_true, all_preds = [], []
    # Find where season 2425 starts
    s2425_start = None
    for i, row in subset.iterrows():
        if row["season"] == 2425:
            s2425_start = subset.index.get_loc(i)
            break

    if s2425_start is None:
        return 0, 0, [], []

    fold_start = s2425_start
    while fold_start + val_size + step <= n:
        train_end = fold_start
        val_end = fold_start + val_size
        test_end = val_end + step

        X_all = subset[feat_list].copy()
        y_all = subset["result"]
        X_tr = X_all.iloc[:train_end]
        y_tr = y_all.iloc[:train_end]
        X_v = X_all.iloc[fold_start:val_end]
        y_v = y_all.iloc[fold_start:val_end]
        X_te = X_all.iloc[val_end:test_end]
        y_te = y_all.iloc[val_end:test_end]

        med = X_tr.median()
        med = med.fillna(0)
        X_tr = X_tr.fillna(med)
        X_v = X_v.fillna(med)
        X_te = X_te.fillna(med)

        var_mask = X_tr.std() > 1e-10
        feat_active = [f for f, v in zip(feat_list, var_mask) if v]
        if len(feat_active) < 5:
            fold_start += step
            continue

        mi = mutual_info_classif(X_tr[feat_active], y_tr, random_state=42)
        mi_rank = pd.Series(mi, index=feat_active).sort_values(ascending=False)

        preds = strategy_fn(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank)
        all_preds.extend(preds)
        all_true.extend(y_te.values.tolist())
        fold_start += step

    if len(all_true) == 0:
        return 0, 0, [], []
    return accuracy_score(all_true, all_preds), len(all_true), all_true, all_preds

acc_recent_base, n_r, _, _ = walk_forward_recent(base_feats, strategy_dynamic)
acc_recent_all, n_r2, yt_r, yp_r = walk_forward_recent(all_feats, strategy_dynamic)
print(f"  Dynamic LR (base, recent):  {acc_recent_base:.4f} ({n_r} matches)")
print(f"  Dynamic LR (+player, recent): {acc_recent_all:.4f} ({n_r2} matches)")
if n_r > 0:
    print(f"  Player data impact: {acc_recent_all - acc_recent_base:+.4f}")

# ── Feature importance: are player features being selected? ──
print("\n" + "=" * 65)
print("TOP MI FEATURES (last fold, all features)")
print("=" * 65)

# Compute MI on the last training set
last_train_end = n - 76
X_last = subset[all_feats].iloc[:last_train_end].copy()
y_last = subset["result"].iloc[:last_train_end]
X_last = X_last.fillna(X_last.median())
mi = mutual_info_classif(X_last, y_last, random_state=42)
mi_df = pd.Series(mi, index=all_feats).sort_values(ascending=False)

print("\nTop 40 features:")
for i, (feat, score) in enumerate(mi_df.head(40).items()):
    is_player = "player" in feat
    marker = " [PLAYER]" if is_player else ""
    print(f"  {i+1:2d}. {feat:45s} {score:.4f}{marker}")

# Count player features in top-k
for k in [20, 30, 40, 50]:
    player_in_topk = sum(1 for f in mi_df.head(k).index if "player" in f)
    print(f"\n  Player features in top-{k}: {player_in_topk}/{k}")

# ── Summary ──────────────────────────────────────────────────
print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)
print(f"""
Full walk-forward (1026 matches, all seasons):
  Base features only:      {acc_base_f3:.4f} (Fixed-3) / {acc_base_dyn:.4f} (Dynamic)
  Base + Player features:  {acc_all_f3:.4f} (Fixed-3) / {acc_all_dyn:.4f} (Dynamic)
  Impact of player data:   {acc_all_dyn - acc_base_dyn:+.4f}

Recent seasons only (2425+2526, where player data exists):
  Base only:               {acc_recent_base:.4f} ({n_r} matches)
  Base + Player:           {acc_recent_all:.4f} ({n_r2} matches)  
  Impact:                  {acc_recent_all - acc_recent_base:+.4f}

NOTE: Player features are SEASON-LEVEL from the PRIOR season.
They contribute a fixed team quality signal that doesn't change match-to-match.
The odds already encode this information (bookmakers know squad quality),
so improvement may be marginal.
""")

# Print classification report if best model improved
if acc_all_dyn > acc_base_dyn:
    print(f"\nClassification report (Dynamic LR, all features):")
    print(classification_report(yt_dyn, yp_dyn, target_names=["Home", "Draw", "Away"]))
