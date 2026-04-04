"""
Final accuracy push: dynamic per-fold ensemble selection + feature engineering experiments.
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

df = load_match_data()
df = build_features(df)
df = add_momentum_features(df)
df = add_scoring_patterns(df)
df = add_odds_derived_features(df)

all_feats = get_all_feature_columns(df)
subset = df.dropna(subset=['result']).copy()
n = len(subset)

print(f"Total matches: {n}, Features: {len(all_feats)}")
print("=" * 60)

# ── Walk-forward engine ──────────────────────────────────────
def walk_forward(strategy_fn, name, step=38, val_size=38, min_train=380):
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

    acc = accuracy_score(all_true, all_preds)
    return acc, len(all_true), all_true, all_preds

# ── Model configs ────────────────────────────────────────────
CONFIGS_18 = [
    (10, 0.05), (12, 0.05), (12, 0.1), (12, 0.3),
    (14, 0.1), (14, 0.3), (16, 0.1), (16, 0.3), (16, 0.5),
    (18, 0.3), (20, 0.3), (20, 0.5),
    (24, 0.05), (24, 0.3), (24, 0.5), (24, 1.0),
    (28, 0.3), (32, 0.3),
]

def train_pool(X_tr, y_tr, X_v, X_te, mi_rank, configs):
    """Train all models, return val/test probs and val accuracies."""
    pool_v, pool_t, pool_accs = [], [], []
    for k, C in configs:
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xvs = sc.transform(X_v[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        pv = lr.predict_proba(Xvs)
        pt = lr.predict_proba(Xtes)
        acc = accuracy_score(X_v.index.map(lambda i: subset.iloc[i]['result']).values
                             if hasattr(X_v.index, 'map') else [],
                             lr.predict(Xvs)) if False else 0
        pool_v.append(pv)
        pool_t.append(pt)
    return pool_v, pool_t


# ── Strategy 1: Dynamic top-N selection ──────────────────────
def strategy_dynamic(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    pool_v, pool_t = [], []
    pool_accs = []
    for k, C in CONFIGS_18:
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
    for nm in range(2, min(10, len(CONFIGS_18))):
        idx = sorted_idx[:nm]
        avg_v = np.mean([pool_v[i] for i in idx], axis=0)
        avg_t = np.mean([pool_t[i] for i in idx], axis=0)
        vacc = accuracy_score(y_v, np.argmax(avg_v, axis=1))
        if vacc > best_acc:
            best_acc = vacc
            best_preds = np.argmax(avg_t, axis=1)
    return best_preds.tolist()


# ── Strategy 2: Fixed top-3 (baseline) ──────────────────────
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


# ── Strategy 3: Dynamic + margin draw detection ─────────────
def strategy_dynamic_draw(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    pool_v, pool_t, pool_accs = [], [], []
    for k, C in CONFIGS_18:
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

    # Find best N and margin threshold on val
    best_vacc, best_preds = 0, None
    for nm in range(2, 8):
        idx = sorted_idx[:nm]
        avg_v = np.mean([pool_v[i] for i in idx], axis=0)
        avg_t = np.mean([pool_t[i] for i in idx], axis=0)
        for mthr in [0.0, 0.005, 0.01, 0.02]:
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


# ── Strategy 4: Weighted ensemble by val accuracy ────────────
def strategy_weighted(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    pool_v, pool_t, pool_accs = [], [], []
    for k, C in CONFIGS_18:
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

    # Weight top-5 models by their val accuracy
    sorted_idx = np.argsort(pool_accs)[::-1]
    top5 = sorted_idx[:5]
    weights = np.array([pool_accs[i] for i in top5])
    weights = weights / weights.sum()
    avg_t = np.zeros_like(pool_t[0])
    for i, idx in enumerate(top5):
        avg_t += weights[i] * pool_t[idx]
    return np.argmax(avg_t, axis=1).tolist()


# ── Strategy 5: Two-stage (H/A vs D) ────────────────────────
def strategy_two_stage(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    k, C = 20, 0.3
    top = mi_rank.head(k).index.tolist()
    sc = StandardScaler()
    Xtrs = sc.fit_transform(X_tr[top])
    Xtes = sc.transform(X_te[top])

    # Stage 1: Is it a draw?
    y_draw = (y_tr == 1).astype(int)
    lr1 = LogisticRegression(C=0.1, max_iter=3000, random_state=42)
    lr1.fit(Xtrs, y_draw)
    draw_prob = lr1.predict_proba(Xtes)[:, 1]

    # Stage 2: Home vs Away
    mask_ha = y_tr != 1
    lr2 = LogisticRegression(C=C, max_iter=3000, random_state=42)
    lr2.fit(Xtrs[mask_ha.values], y_tr[mask_ha])
    ha_preds = lr2.predict(Xtes)

    # Use val to find draw threshold
    Xvs = sc.transform(X_v[top])
    dprob_v = lr1.predict_proba(Xvs)[:, 1]
    ha_preds_v = lr2.predict(Xvs)

    best_vacc, best_thr = 0, 0.5
    for thr in np.arange(0.28, 0.42, 0.01):
        preds_v = [1 if dp > thr else hp for dp, hp in zip(dprob_v, ha_preds_v)]
        vacc = accuracy_score(y_v, preds_v)
        if vacc > best_vacc:
            best_vacc = vacc
            best_thr = thr

    preds = [1 if dp > best_thr else hp for dp, hp in zip(draw_prob, ha_preds)]
    return preds


# ── Strategy 6: Confidence-based selective prediction ────────
# (predicts only when confident, abstains otherwise → treated as draw)
def strategy_confidence(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    pool_v, pool_t, pool_accs = [], [], []
    for k, C in CONFIGS_18:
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

    sorted_idx = np.argsort(pool_accs)[::-1][:3]
    avg_v = np.mean([pool_v[i] for i in sorted_idx], axis=0)
    avg_t = np.mean([pool_t[i] for i in sorted_idx], axis=0)

    # Find confidence threshold on val that maximizes acc
    best_vacc, best_ct = 0, 0
    for ct in np.arange(0.0, 0.15, 0.01):
        preds_v = []
        for p in avg_v:
            if np.max(p) < (1/3 + ct):
                preds_v.append(1)  # not confident → draw
            else:
                preds_v.append(np.argmax(p))
        vacc = accuracy_score(y_v, preds_v)
        if vacc > best_vacc:
            best_vacc = vacc
            best_ct = ct

    preds_t = []
    for p in avg_t:
        if np.max(p) < (1/3 + best_ct):
            preds_t.append(1)
        else:
            preds_t.append(np.argmax(p))
    return preds_t


# ── Strategy 7: Per-fold C tuning ────────────────────────────
def strategy_tune_C(X_tr, y_tr, X_v, y_v, X_te, y_te, mi_rank):
    best_vacc, best_preds = 0, None
    for k in [12, 16, 20, 24]:
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xvs = sc.transform(X_v[top])
        Xtes = sc.transform(X_te[top])
        for C in [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
            lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
            lr.fit(Xtrs, y_tr)
            vacc = accuracy_score(y_v, lr.predict(Xvs))
            if vacc > best_vacc:
                best_vacc = vacc
                best_preds = lr.predict(Xtes).tolist()
    return best_preds


# ── Run all ──────────────────────────────────────────────────
strategies = [
    ("Fixed_LR3", strategy_fixed3),
    ("Dynamic_TopN", strategy_dynamic),
    ("Dynamic_Draw", strategy_dynamic_draw),
    ("Weighted_Top5", strategy_weighted),
    ("TwoStage_Draw", strategy_two_stage),
    ("Confidence", strategy_confidence),
    ("TuneC_PerFold", strategy_tune_C),
]

print(f"\n{'Strategy':<25} {'Accuracy':>8} {'Matches':>8}")
print("-" * 45)
best_acc, best_name = 0, ""
best_true, best_pred = None, None
for name, fn in strategies:
    acc, nm, yt, yp = walk_forward(fn, name)
    marker = " ***" if acc >= 0.58 else (" **" if acc >= 0.55 else "")
    print(f"{name:<25} {acc:>8.4f} {nm:>8}{marker}")
    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_true = yt
        best_pred = yp

print(f"\nBest: {best_name} = {best_acc:.4f}")
print(f"\nClassification report ({best_name}):")
print(classification_report(best_true, best_pred, target_names=['Home','Draw','Away']))

# Also compute per-season accuracy for the best
print("\nPer-season breakdown:")
subset2 = subset.copy()
subset2['pred'] = np.nan
# Reconstruct fold indices
fold_start = 380
fold_idx = 0
pred_idx = 0
seasons = []
while fold_start + 76 <= n:
    val_end = fold_start + 38
    test_end = val_end + 38
    for i in range(val_end, test_end):
        if pred_idx < len(best_pred):
            subset2.iloc[i, subset2.columns.get_loc('pred')] = best_pred[pred_idx]
            pred_idx += 1
    fold_start += 38

mask = subset2['pred'].notna()
result_df = subset2[mask].copy()
result_df['correct'] = (result_df['pred'] == result_df['result']).astype(int)
for season in sorted(result_df['Season'].unique()):
    sdf = result_df[result_df['Season'] == season]
    print(f"  Season {season}: {sdf['correct'].mean():.4f} ({len(sdf)} matches)")
