"""Draw detection grid search with LR ensemble walk-forward."""
import pandas as pd
import numpy as np
from pipeline_builder import load_match_data, build_features
from pipeline_builder_v4 import (
    add_momentum_features, add_scoring_patterns,
    add_odds_derived_features, get_all_feature_columns,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings("ignore")

df = load_match_data()
df = build_features(df)
df = add_momentum_features(df)
df = add_scoring_patterns(df)
df = add_odds_derived_features(df)

all_feats = get_all_feature_columns(df)
subset = df.dropna(subset=["result"]).copy()
n = len(subset)

# Precompute all fold data to avoid redundant MI computation
print("Precomputing fold data...")
folds = []
fold_start = 380
while fold_start + 76 <= n:
    train_end = fold_start
    test_end = fold_start + 38

    X_all = subset[all_feats].copy()
    y_all = subset["result"]
    X_tr = X_all.iloc[:train_end]
    y_tr = y_all.iloc[:train_end]
    X_te = X_all.iloc[fold_start:test_end]
    y_te = y_all.iloc[fold_start:test_end]

    med = X_tr.median()
    X_tr = X_tr.fillna(med)
    X_te = X_te.fillna(med)

    mi = mutual_info_classif(X_tr, y_tr, random_state=42)
    mi_rank = pd.Series(mi, index=all_feats).sort_values(ascending=False)

    # Precompute ensemble probabilities
    model_probs = []
    for k, C in [(12, 0.3), (16, 0.3), (24, 0.3)]:
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000)
        lr.fit(Xtrs, y_tr)
        model_probs.append(lr.predict_proba(Xtes))

    avg_probs = np.mean(model_probs, axis=0)
    folds.append((avg_probs, y_te.values))
    fold_start += 38

print(f"  {len(folds)} folds precomputed")

# Grid search over draw strategies
results = {}
for margin_threshold in np.arange(0.00, 0.16, 0.005):
    for draw_boost in np.arange(0.00, 0.12, 0.005):
        all_true = []
        all_preds = []

        for avg_probs, y_te in folds:
            for p in avg_probs:
                adj = p.copy()
                adj[1] += draw_boost
                adj /= adj.sum()

                sorted_p = np.sort(adj)[::-1]
                margin = sorted_p[0] - sorted_p[1]

                if margin < margin_threshold:
                    all_preds.append(1)
                else:
                    all_preds.append(np.argmax(adj))

            all_true.extend(y_te.tolist())

        acc = accuracy_score(all_true, all_preds)
        results[(margin_threshold, draw_boost)] = acc

# Find best
best_key = max(results, key=results.get)
best_acc = results[best_key]

sorted_res = sorted(results.items(), key=lambda x: x[1], reverse=True)
print("\nTop draw-detection configurations:")
for (mt, db), v in sorted_res[:20]:
    marker = " ***" if v >= 0.58 else (" **" if v >= 0.55 else "")
    print(f"  margin<{mt:.3f} draw_boost={db:.3f}: {v:.4f}{marker}")

baseline = results.get((0.0, 0.0), 0)
print(f"\nBaseline (no adjustment): {baseline:.4f}")
print(f"Best: margin<{best_key[0]:.3f} boost={best_key[1]:.3f} = {best_acc:.4f}")
print(f"Improvement over baseline: {best_acc - baseline:+.4f}")

# Show classification report for best
all_true = []
all_preds = []
for avg_probs, y_te in folds:
    for p in avg_probs:
        adj = p.copy()
        adj[1] += best_key[1]
        adj /= adj.sum()
        sorted_p = np.sort(adj)[::-1]
        margin = sorted_p[0] - sorted_p[1]
        if margin < best_key[0]:
            all_preds.append(1)
        else:
            all_preds.append(np.argmax(adj))
    all_true.extend(y_te.tolist())

print("\nClassification report (best config):")
print(classification_report(all_true, all_preds, target_names=["Home", "Draw", "Away"]))

# Also try: predict draw when draw probability exceeds threshold
print("\n--- ALTERNATIVE: Draw probability threshold ---")
for draw_prob_thr in np.arange(0.20, 0.45, 0.01):
    all_true2 = []
    all_preds2 = []
    for avg_probs, y_te in folds:
        for p in avg_probs:
            if p[1] > draw_prob_thr:
                all_preds2.append(1)
            else:
                all_preds2.append(np.argmax(p))
        all_true2.extend(y_te.tolist())
    acc = accuracy_score(all_true2, all_preds2)
    marker = " **" if acc >= 0.55 else (" *" if acc >= 0.54 else "")
    print(f"  draw_prob>{draw_prob_thr:.2f}: {acc:.4f}{marker}")
