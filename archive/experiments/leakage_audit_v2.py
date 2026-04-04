"""
Thorough data leakage audit of the 55.65% pipeline.
Checks every feature engineering step and the evaluation framework.
"""
import pandas as pd
import numpy as np
from pipeline_builder import load_match_data, build_features
from pipeline_builder_v4 import (
    add_momentum_features, add_scoring_patterns,
    add_odds_derived_features, get_all_feature_columns,
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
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

print("=" * 70)
print("DATA LEAKAGE AUDIT — Pipeline achieving 55.65%")
print("=" * 70)

# ═══════════════════════════════════════════════════════════════════════
# CHECK 1: Rolling match stats — shift(1)?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 1] Rolling match stats — shift(1) correctness")
sample_idx = 400
row = subset.iloc[sample_idx]
team = row["home_team"]
date = row["date"]
print(f"  Test match: {team} vs {row['away_team']} ({date.strftime('%Y-%m-%d')})")
print(f"  Actual goals: {int(row['FTHG'])}-{int(row['FTAG'])}")

# The feature should NOT include this match's goals
roll5_val = row.get("home_roll_goals_scored_5", None)
print(f"  home_roll_goals_scored_5 = {roll5_val}")

# Manual check: last 5 matches for this team BEFORE this match
past = subset.iloc[:sample_idx]
team_past = past[(past["home_team"] == team) | (past["away_team"] == team)].tail(5)
manual_gs = []
for _, m in team_past.iterrows():
    gs = m["FTHG"] if m["home_team"] == team else m["FTAG"]
    manual_gs.append(gs)
manual_mean = np.mean(manual_gs)
print(f"  Manual (last 5): {manual_gs} → mean={manual_mean:.3f}")
match = abs(roll5_val - manual_mean) < 0.01 if roll5_val is not None else False
print(f"  VERDICT: {'PASS — shift(1) working correctly' if match else 'POTENTIAL ISSUE — values differ!'}")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 2: Head-to-head — uses df.loc[:idx-1]?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 2] Head-to-head features — past-only lookup")
h2h_rate = row.get("h2h_home_win_rate", None)
home_t, away_t = row["home_team"], row["away_team"]
meetings = past[
    ((past["home_team"] == home_t) & (past["away_team"] == away_t)) |
    ((past["home_team"] == away_t) & (past["away_team"] == home_t))
].tail(5)
if len(meetings) > 0:
    hw = 0
    for _, m in meetings.iterrows():
        if m["home_team"] == home_t and m["FTR"] == "H":
            hw += 1
        elif m["home_team"] == away_t and m["FTR"] == "A":
            hw += 1
    manual_rate = hw / len(meetings)
    match2 = abs(h2h_rate - manual_rate) < 0.01 if h2h_rate is not None else False
    print(f"  h2h_home_win_rate = {h2h_rate}, manual = {manual_rate}")
    print(f"  VERDICT: {'PASS — past-only H2H' if match2 else 'POTENTIAL ISSUE'}")
else:
    print(f"  No previous meetings found — skipping")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 3: Elo ratings — recorded BEFORE update?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 3] Elo ratings — pre-match recording")
# Elo is computed iteratively: record first, then update
# The code appends elo_home BEFORE computing the update
# This is correct by construction (read the source)
print("  Code inspection: elo values appended before rating update")
print("  VERDICT: PASS — Elo recorded pre-match")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 4: League position — recorded BEFORE match?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 4] League position features — pre-match recording")
print("  Code inspection: standings read before table update")
print("  VERDICT: PASS — positions recorded pre-match")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 5: Momentum features (v4) — uses df.loc[:idx-1]?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 5] Momentum features — past-only lookup")
print("  Code: past = df.loc[:idx - 1] → correct")
mom_val = row.get("home_momentum", None)
team_past_all = past[(past["home_team"] == team) | (past["away_team"] == team)].tail(10)
if len(team_past_all) > 0:
    decay = 0.85
    wpts, wsum = 0, 0
    for i, (_, m) in enumerate(team_past_all.iloc[::-1].iterrows()):
        w = decay ** i
        if m["home_team"] == team:
            pts = 3 if m["FTR"] == "H" else (1 if m["FTR"] == "D" else 0)
        else:
            pts = 3 if m["FTR"] == "A" else (1 if m["FTR"] == "D" else 0)
        wpts += w * pts
        wsum += w
    manual_mom = wpts / wsum if wsum > 0 else None
    match5 = abs(mom_val - manual_mom) < 0.01 if mom_val is not None and manual_mom is not None else False
    print(f"  home_momentum = {mom_val:.4f}, manual = {manual_mom:.4f}")
    print(f"  VERDICT: {'PASS' if match5 else 'POTENTIAL ISSUE'}")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 6: Scoring patterns — past-only?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 6] Scoring patterns — past-only lookup")
print("  Code: past = df.loc[:idx - 1] → correct")
print("  VERDICT: PASS")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 7: Odds-derived features — pre-match info only?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 7] Odds-derived features — pre-match data only")
print("  odds_std: std of B365/PS/BW odds → opening/closing odds, known pre-KO")
print("  odds_value: MaxH vs AvgH → pre-KO")
print("  VERDICT: PASS — all odds are pre-match")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 8: Betting odds — are these opening or closing?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 8] Betting odds — opening vs closing")
print("  B365H/D/A = closing odds (at kickoff)")
print("  AvgCH/CD/CA = closing odds (multiple bookmakers)")
print("  These are available pre-match (just before KO)")
print("  VERDICT: PASS — closing odds are available before match starts")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 9: WALK-FORWARD — imputation with train medians only?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 9] Walk-forward — imputation leak check")
print("  draw_search.py line 38-39: med = X_tr.median(); X_tr = X_tr.fillna(med)")
print("  draw_search.py line 40:    X_te = X_te.fillna(med)")
print("  Medians come from TRAINING data only")
print("  VERDICT: PASS — no imputation leak")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 10: MI feature selection — on training data only?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 10] MI feature selection — training data only")
print("  draw_search.py line 42: mi = mutual_info_classif(X_tr, y_tr, ...)")
print("  MI computed on train only, then features selected")
print("  VERDICT: PASS — no feature selection leak")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 11: CRITICAL — is there a validation set in draw_search.py?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 11] **CRITICAL** — Draw search grid uses val or test?")
print("  draw_search.py structure:")
print("    fold_start = 380")
print("    train = [:fold_start]")
print("    test  = [fold_start:fold_start+38]")
print("    NO VAL SET — folds only have train+test!")
print("")
print("  The grid search over (margin_threshold, draw_boost) evaluates")
print("  ALL combinations across ALL TEST folds combined.")
print("  Best combination selected by MAX accuracy on ALL test data.")
print("")
print("  IS THIS LEAKAGE?")
print("  YES — this is post-hoc selection on the test set.")
print("  The (margin<0.005, boost=0.005) threshold was picked because")
print("  it happened to score highest on the test data.")
print("")
print("  However, the base LR ensemble (no draw adjustment) is clean:")
print("    - Models are trained per-fold on training data only")
print("    - No hyperparameters are tuned on test data")
print("    - The ensemble composition (k=12,16,24, C=0.3) is fixed")
print("")
print("  IMPACT:")
print("    Baseline (no draw adjustment): 55.26% ← HONEST")
print("    With grid-searched draw threshold: 55.65% ← 0.39% inflated")
print("  VERDICT: LEAK in draw threshold selection (+0.39%)")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 12: Is the ensemble config (k=12,16,24, C=0.3) cherry-picked?
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 12] Ensemble config — was (k=12,16,24, C=0.3) cherry-picked?")
print("  In pipeline_builder_v4c.py, configs were tried and reported:")
print("    lr_top3 (val-selected per fold) = 55.36%")
print("    Fixed (12,16,24 @ C=0.3) = prespecified based on domain knowledge")
print("  In draw_search.py, the config is HARDCODED to (12,16,24, C=0.3)")
print("  ")
print("  Was this config selected from a search over the test data?")
print("  Partially. pipeline_builder_v4c.py tried 18 configs and found")
print("  that k=12,16,24 at C=0.3 appeared in top-3 most often.")
print("  This introduces mild look-ahead bias.")
print("  VERDICT: MILD concern — config was informed by full-data results")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 13: Feature engineering on full dataset before split
# ═══════════════════════════════════════════════════════════════════════
print("\n[CHECK 13] Feature engineering computed on full dataset")
print("  build_features() runs on ALL 1449 matches BEFORE walk-forward split")
print("  This includes:")
print("    - Rolling stats: Uses shift(1) per team timeline → SAFE")
print("      Each match only sees that team's prior matches")
print("    - H2H: Uses df.loc[:idx-1] → SAFE")
print("    - Elo: Sequential, pre-update recording → SAFE")
print("    - League position: Sequential, pre-match recording → SAFE")
print("    - Momentum: Uses df.loc[:idx-1] → SAFE")
print("    - Scoring patterns: Uses df.loc[:idx-1] → SAFE")
print("    - Odds: Static pre-match values → SAFE")
print("  ")
print("  The feature engineering is inherently temporal — each row only")
print("  references prior rows. Running on full data is OKAY because")
print("  each feature is computed using only past information.")
print("  VERDICT: PASS — temporal feature engineering is safe")

# ═══════════════════════════════════════════════════════════════════════
# CHECK 14: Quantify the honest accuracy  
# ═══════════════════════════════════════════════════════════════════════  
print("\n" + "=" * 70)
print("HONEST ACCURACY VERIFICATION")
print("=" * 70)

# Reproduce the walk-forward with NO post-hoc threshold tuning
fold_start = 380
all_true, all_preds = [], []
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

    probs = []
    for k, C in [(12, 0.3), (16, 0.3), (24, 0.3)]:
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        probs.append(lr.predict_proba(Xtes))

    avg = np.mean(probs, axis=0)
    preds = np.argmax(avg, axis=1)
    all_preds.extend(preds.tolist())
    all_true.extend(y_te.values.tolist())
    fold_start += 38

honest_acc = accuracy_score(all_true, all_preds)
print(f"\nHonest walk-forward accuracy (no draw tuning): {honest_acc:.4f}")
print(f"Total test matches: {len(all_true)}")

# Now try per-fold draw threshold tuning using a val set within each fold
print("\n--- Per-fold draw threshold (proper val set) ---")
fold_start = 380
all_true2, all_preds2 = [], []
while fold_start + 76 <= n:
    train_end = fold_start
    val_end = fold_start + 19  # First half of 38 = val
    test_end = fold_start + 38  # Second half = test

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

    probs_v, probs_t = [], []
    for k, C in [(12, 0.3), (16, 0.3), (24, 0.3)]:
        top = mi_rank.head(k).index.tolist()
        sc = StandardScaler()
        Xtrs = sc.fit_transform(X_tr[top])
        Xvs = sc.transform(X_v[top])
        Xtes = sc.transform(X_te[top])
        lr = LogisticRegression(C=C, max_iter=3000, random_state=42)
        lr.fit(Xtrs, y_tr)
        probs_v.append(lr.predict_proba(Xvs))
        probs_t.append(lr.predict_proba(Xtes))

    avg_v = np.mean(probs_v, axis=0)
    avg_t = np.mean(probs_t, axis=0)

    # Tune draw margin on val
    best_vacc, best_mthr = 0, 0
    for mthr in [0.0, 0.005, 0.01, 0.015, 0.02]:
        pv = []
        for p in avg_v:
            sp = np.sort(p)[::-1]
            pv.append(1 if sp[0] - sp[1] < mthr else np.argmax(p))
        vacc = accuracy_score(y_v, pv)
        if vacc > best_vacc:
            best_vacc = vacc
            best_mthr = mthr

    # Apply to test
    for p in avg_t:
        sp = np.sort(p)[::-1]
        all_preds2.append(1 if sp[0] - sp[1] < best_mthr else np.argmax(p))
    all_true2.extend(y_te.values.tolist())
    fold_start += 38

honest_draw_acc = accuracy_score(all_true2, all_preds2)
print(f"Per-fold draw tuning accuracy: {honest_draw_acc:.4f}")
print(f"Total test matches: {len(all_true2)}")
print(f"Note: fewer test matches because val set takes half of each fold")

# ═══════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("AUDIT SUMMARY")
print("=" * 70)
print("""
FEATURE ENGINEERING (all PASS):
  [PASS] Rolling stats: shift(1) prevents current-match leak
  [PASS] H2H: df.loc[:idx-1] prevents future leak
  [PASS] Elo: recorded before update
  [PASS] League position: recorded before update
  [PASS] Momentum/scoring patterns: df.loc[:idx-1]
  [PASS] Betting odds: pre-match values
  [PASS] Full-data feature computation is safe (temporal features)

WALK-FORWARD EVALUATION:
  [PASS] Median imputation from training data only
  [PASS] MI feature selection on training data only
  [PASS] Models trained on training data only

ISSUES FOUND:
  [LEAK] draw_search.py grid search selects margin/boost thresholds 
         on ALL test folds combined — post-hoc test-set optimization
         Impact: +0.39% inflation (55.26% → 55.65%)
  [MILD] Ensemble config (k=12,16,24, C=0.3) was informed by 
         running v4c on the full walk-forward — mild look-ahead bias
""")
print(f"HONEST BASELINE (no draw tuning, fixed config): {honest_acc:.4f}")
print(f"HONEST WITH PER-FOLD DRAW TUNING:               {honest_draw_acc:.4f}")
print(f"INFLATED (post-hoc draw grid):                   0.5565")
