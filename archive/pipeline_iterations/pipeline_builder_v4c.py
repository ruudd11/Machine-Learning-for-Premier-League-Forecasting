"""
Pipeline v4c — Big Diverse Ensemble with Walk-Forward
"""
import pandas as pd
import numpy as np
import json
from pipeline_builder import load_match_data, build_features, get_feature_columns
from pipeline_builder_v4 import (
    add_momentum_features, add_scoring_patterns,
    add_odds_derived_features, get_all_feature_columns,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import mutual_info_classif
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "data"

print("Loading...")
df = load_match_data()
df = build_features(df)
df = add_momentum_features(df)
df = add_scoring_patterns(df)
df = add_odds_derived_features(df)

all_feats = get_all_feature_columns(df)
subset = df.dropna(subset=["result"]).copy()
n = len(subset)

all_true = []
ens_variants = {}

fold_start = 380
fold_count = 0
while fold_start + 38 + 38 <= n:
    train_end = fold_start
    val_end = fold_start + 38
    test_end = val_end + 38

    X_all = subset[all_feats].copy()
    y_all = subset["result"]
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

    model_pool = []

    # 14 LR models
    lr_configs = [
        (12, 0.05), (12, 0.3), (16, 0.05), (16, 0.3), (16, 0.5),
        (20, 0.05), (20, 0.3), (20, 0.5), (24, 0.05), (24, 0.3),
        (24, 0.5), (28, 0.3), (32, 0.3), (32, 0.5),
    ]
    for k, C in lr_configs:
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xvs = sc.transform(X_v[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000)
        lr.fit(Xtrs, y_tr)
        vp = lr.predict_proba(Xvs)
        tp = lr.predict_proba(Xtes)
        vacc = accuracy_score(y_v, np.argmax(vp, axis=1))
        model_pool.append(("LR", vp, tp, vacc))

    # 2 RF models
    for k in [20, 24]:
        top = mi_rank.head(k).index.tolist()
        rf = RandomForestClassifier(n_estimators=500, max_depth=5, min_samples_leaf=15, random_state=42, n_jobs=-1)
        rf.fit(X_tr[top], y_tr)
        vp = rf.predict_proba(X_v[top])
        tp = rf.predict_proba(X_te[top])
        vacc = accuracy_score(y_v, np.argmax(vp, axis=1))
        model_pool.append(("RF", vp, tp, vacc))

    # 2 LGBM models
    for k, nl in [(20, 6), (24, 8)]:
        top = mi_rank.head(k).index.tolist()
        lgbm = LGBMClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.02,
            min_child_weight=25, subsample=0.7, colsample_bytree=0.6,
            reg_alpha=2.0, reg_lambda=5.0, num_leaves=nl,
            random_state=42, verbose=-1,
        )
        lgbm.fit(X_tr[top], y_tr)
        vp = lgbm.predict_proba(X_v[top])
        tp = lgbm.predict_proba(X_te[top])
        vacc = accuracy_score(y_v, np.argmax(vp, axis=1))
        model_pool.append(("LGBM", vp, tp, vacc))

    val_accs = [m[3] for m in model_pool]
    test_probs = [m[2] for m in model_pool]

    def ens_topN(nm):
        idx = np.argsort(val_accs)[-nm:]
        return np.mean([test_probs[i] for i in idx], axis=0)

    def ens_topN_w(nm):
        idx = np.argsort(val_accs)[-nm:]
        w = np.array([val_accs[i] for i in idx])
        w = w / w.sum()
        return sum(wi * test_probs[i] for wi, i in zip(w, idx))

    def ens_lr_topN(nm):
        lr_idx = [i for i, m in enumerate(model_pool) if m[0] == "LR"]
        lr_va = [(val_accs[i], i) for i in lr_idx]
        lr_va.sort(reverse=True)
        top_idx = [i for _, i in lr_va[:nm]]
        return np.mean([test_probs[i] for i in top_idx], axis=0)

    strategies = {
        "all_avg": np.mean(test_probs, axis=0),
        "top3": ens_topN(3),
        "top5": ens_topN(5),
        "top7": ens_topN(7),
        "top10": ens_topN(10),
        "top3_w": ens_topN_w(3),
        "top5_w": ens_topN_w(5),
        "top7_w": ens_topN_w(7),
        "top10_w": ens_topN_w(10),
        "lr_avg": ens_lr_topN(14),
        "lr_top3": ens_lr_topN(3),
        "lr_top5": ens_lr_topN(5),
        "lr_top7": ens_lr_topN(7),
        "lr_top10": ens_lr_topN(10),
    }

    for sname, tp in strategies.items():
        if sname not in ens_variants:
            ens_variants[sname] = []
        ens_variants[sname].extend(np.argmax(tp, axis=1).tolist())

    all_true.extend(y_te.values.tolist())
    fold_start += 38
    fold_count += 1

print(f"\nWalk-forward: {fold_count} folds, {len(all_true)} test matches")
print()

sorted_ens = []
for sname, preds in ens_variants.items():
    acc = accuracy_score(all_true, preds)
    sorted_ens.append((sname, acc))

sorted_ens.sort(key=lambda x: x[1], reverse=True)
print(f"  {'Strategy':<23s} {'Accuracy':>8s}")
print(f"  {'-'*23} {'-'*8}")
for sname, acc in sorted_ens:
    marker = " ***" if acc >= 0.58 else (" **" if acc >= 0.55 else (" *" if acc >= 0.54 else ""))
    print(f"  {sname:<23s} {acc:.4f}{marker}")

best_name, best_acc = sorted_ens[0]
print(f"\nBEST: {best_name} = {best_acc:.4f}")

# Classification report for best
best_preds = ens_variants[best_name]
print(classification_report(all_true, best_preds, target_names=["Home", "Draw", "Away"]))

# Save
output = {
    "pipeline": "v4c_big_ensemble",
    "best_model": best_name,
    "best_accuracy": best_acc,
    "results": {s: {"accuracy": round(a, 4)} for s, a in sorted_ens},
}
with open(f"{DATA_DIR}/pipeline_v4c_results.json", "w") as f:
    json.dump(output, f, indent=2)
print(f"Saved to {DATA_DIR}/pipeline_v4c_results.json")
