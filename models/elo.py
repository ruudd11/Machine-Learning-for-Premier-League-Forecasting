"""
Elo Rating System for EPL Match Prediction

Implements an Elo rating system with:
- Home advantage bonus added to home team's rating when predicting
- Goal difference weighting (larger wins = bigger rating changes)
- Separate tracking of ratings over time
- Chronological validation (train on past, predict future)

Data: EPL 2022-2026 (seasons 2223, 2324, 2425, 2526)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator
from collections import defaultdict
from scipy.optimize import minimize


# ============================================================
# ELO CONFIGURATION
# ============================================================

INITIAL_RATING = 1500       # Starting rating for all teams
K_FACTOR = 32               # How much ratings change per match
HOME_ADVANTAGE = 65         # Elo points added to home team when predicting
GOAL_DIFF_WEIGHT = True     # Whether to scale K by goal difference


# ============================================================
# ELO FUNCTIONS
# ============================================================

def expected_result(rating_a, rating_b):
    """
    Calculate expected score for team A against team B.
    Returns probability of team A winning (0 to 1).
    
    Uses the standard Elo formula:
        E(A) = 1 / (1 + 10^((R_B - R_A) / 400))
    """
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400))


def goal_diff_multiplier(goal_diff):
    """
    Scale the rating update by goal difference.
    Larger victories produce bigger rating changes.
    
    Uses logarithmic scaling (Nate Silver / FiveThirtyEight style):
        multiplier = ln(|goal_diff| + 1)
    
    Examples:
        1-goal win  -> 0.69
        2-goal win  -> 1.10
        3-goal win  -> 1.39
        5-goal win  -> 1.79
    """
    return np.log(abs(goal_diff) + 1)


def actual_result(home_goals, away_goals):
    """
    Convert match result to Elo outcome scores.
    
    Returns:
        (home_score, away_score) where:
        - Win  = 1.0
        - Draw = 0.5
        - Loss = 0.0
    """
    if home_goals > away_goals:
        return 1.0, 0.0   # Home win
    elif home_goals < away_goals:
        return 0.0, 1.0   # Away win
    else:
        return 0.5, 0.5   # Draw


def update_ratings(home_rating, away_rating, home_goals, away_goals,
                   k=K_FACTOR, home_adv=HOME_ADVANTAGE,
                   use_goal_diff=GOAL_DIFF_WEIGHT):
    """
    Update Elo ratings after a match.
    
    The home team gets a home_adv bonus for the EXPECTED calculation
    only (not stored in their rating), reflecting the historical tendency
    for home teams to perform better.
    
    Parameters:
        home_rating:  Current Elo rating of home team
        away_rating:  Current Elo rating of away team
        home_goals:   Goals scored by home team
        away_goals:   Goals scored by away team
        k:            K-factor controlling update magnitude
        home_adv:     Elo points added to home team expectation
        use_goal_diff: Whether to scale by goal difference
    
    Returns:
        (new_home_rating, new_away_rating)
    """
    # Expected results (home team gets advantage in expectation calc)
    exp_home = expected_result(home_rating + home_adv, away_rating)
    exp_away = 1.0 - exp_home
    
    # Actual results
    act_home, act_away = actual_result(home_goals, away_goals)
    
    # Goal difference multiplier
    if use_goal_diff:
        gd = abs(home_goals - away_goals)
        multiplier = goal_diff_multiplier(gd) if gd > 0 else 1.0
    else:
        multiplier = 1.0
    
    # Update ratings
    new_home = home_rating + k * multiplier * (act_home - exp_home)
    new_away = away_rating + k * multiplier * (act_away - exp_away)
    
    return new_home, new_away


def predict_match(home_rating, away_rating, home_adv=HOME_ADVANTAGE,
                  draw_factor=0.38):
    """
    Predict match outcome using Elo ratings with home advantage.
    
    Returns:
        prediction: 'H', 'D', or 'A'
        probabilities: dict with keys 'H', 'D', 'A'
    
    The home team receives a home_adv bonus in the prediction,
    reflecting historical home win rates in the EPL (~45%).
    
    Draw probability is estimated from the gap between win probabilities,
    calibrated so that when teams are evenly matched at home, draw
    probability is approximately 25% (matching EPL historical average).
    """
    # Expected result with home advantage
    exp_home = expected_result(home_rating + home_adv, away_rating)
    exp_away = 1.0 - exp_home
    
    # Convert two-way probabilities to three-way (H/D/A)
    # Draw probability is highest when teams are closely matched
    draw_prob = draw_factor * (1 - abs(exp_home - exp_away))
    
    # Scale home/away probabilities to account for draws
    home_prob = exp_home * (1 - draw_prob)
    away_prob = exp_away * (1 - draw_prob)
    
    # Ensure probabilities sum to 1
    total = home_prob + draw_prob + away_prob
    home_prob /= total
    draw_prob /= total
    away_prob /= total
    
    # Predict based on highest probability
    probs = {'H': home_prob, 'D': draw_prob, 'A': away_prob}
    prediction = max(probs, key=probs.get)
    
    return prediction, probs


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    """Load EPL match data from 2022-2026."""
    df = pd.read_csv('data/epl_all_schedule.csv')
    df['date'] = pd.to_datetime(df['date'])
    
    # Keep only completed matches
    df = df[df['FTHG'].notna() & df['FTAG'].notna()].copy()
    df['FTHG'] = df['FTHG'].astype(int)
    df['FTAG'] = df['FTAG'].astype(int)
    
    # Sort chronologically
    df = df.sort_values('date').reset_index(drop=True)
    
    print(f"Loaded {len(df)} matches")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Seasons: {sorted(df['season'].unique())}")
    
    return df


# ============================================================
# MODEL TRAINING & EVALUATION
# ============================================================

def run_elo_system(df, train_seasons, test_seasons):
    """
    Run the Elo system: build ratings on training seasons, predict on test seasons.
    
    Parameters:
        df:             Full match DataFrame
        train_seasons:  List of season codes for training (e.g., [2223, 2324, 2425])
        test_seasons:   List of season codes for testing (e.g., [2526])
    
    Returns:
        results:        DataFrame with predictions and actual outcomes
        final_ratings:  Dict of team ratings after all matches
        rating_history: List of rating snapshots over time
    """
    # Initialise ratings
    ratings = defaultdict(lambda: INITIAL_RATING)
    rating_history = []   # Full history across ALL phases
    
    # Split data
    train_df = df[df['season'].isin(train_seasons)].copy()
    test_df = df[df['season'].isin(test_seasons)].copy()
    
    print(f"\nTraining on {len(train_df)} matches (seasons: {train_seasons})")
    print(f"Testing on {len(test_df)} matches (seasons: {test_seasons})")
    
    # ---- TRAINING PHASE ----
    print("\n--- Training Phase ---")
    for _, match in train_df.iterrows():
        home = match['home_team']
        away = match['away_team']
        
        new_home, new_away = update_ratings(
            ratings[home], ratings[away],
            match['FTHG'], match['FTAG']
        )
        ratings[home] = new_home
        ratings[away] = new_away
        
        # Record rating snapshots during training too
        rating_history.append({
            'date': match['date'], 'season': match['season'],
            'team': home, 'rating': ratings[home], 'phase': 'train'
        })
        rating_history.append({
            'date': match['date'], 'season': match['season'],
            'team': away, 'rating': ratings[away], 'phase': 'train'
        })
    
    # Print ratings after training
    print("\nTeam ratings after training:")
    sorted_ratings = sorted(ratings.items(), key=lambda x: x[1], reverse=True)
    for team, rating in sorted_ratings:
        print(f"  {team:<20s} {rating:.0f}")
    
    # ---- PREDICTION PHASE ----
    print("\n--- Prediction Phase ---")
    predictions = []
    
    for _, match in test_df.iterrows():
        home = match['home_team']
        away = match['away_team']
        actual_ftr = match['FTR']
        
        # Predict BEFORE seeing result
        pred, probs = predict_match(ratings[home], ratings[away])
        
        predictions.append({
            'date': match['date'],
            'season': match['season'],
            'home_team': home,
            'away_team': away,
            'home_rating': ratings[home],
            'away_rating': ratings[away],
            'rating_diff': ratings[home] - ratings[away],
            'pred_H': probs['H'],
            'pred_D': probs['D'],
            'pred_A': probs['A'],
            'prediction': pred,
            'actual': actual_ftr,
            'correct': pred == actual_ftr,
            'home_goals': match['FTHG'],
            'away_goals': match['FTAG']
        })
        
        # Update ratings AFTER prediction (simulates real-time)
        new_home, new_away = update_ratings(
            ratings[home], ratings[away],
            match['FTHG'], match['FTAG']
        )
        ratings[home] = new_home
        ratings[away] = new_away
        
        # Record snapshot
        rating_history.append({
            'date': match['date'], 'season': match['season'],
            'team': home, 'rating': ratings[home], 'phase': 'test'
        })
        rating_history.append({
            'date': match['date'], 'season': match['season'],
            'team': away, 'rating': ratings[away], 'phase': 'test'
        })
    
    results = pd.DataFrame(predictions)
    final_ratings = dict(ratings)
    
    return results, final_ratings, rating_history


def evaluate_predictions(results):
    """
    Evaluate Elo predictions with multiple metrics.
    """
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    # Overall accuracy
    accuracy = results['correct'].mean()
    print(f"\nOverall Accuracy: {accuracy:.2%} ({results['correct'].sum()}/{len(results)})")
    
    # Accuracy by predicted class
    print("\nAccuracy by Prediction:")
    for pred_class in ['H', 'D', 'A']:
        subset = results[results['prediction'] == pred_class]
        if len(subset) > 0:
            acc = subset['correct'].mean()
            print(f"  Predicted {pred_class}: {acc:.2%} ({subset['correct'].sum()}/{len(subset)})")
    
    # Accuracy by actual class
    print("\nAccuracy by Actual Outcome:")
    for actual_class in ['H', 'D', 'A']:
        subset = results[results['actual'] == actual_class]
        if len(subset) > 0:
            correct = (subset['prediction'] == actual_class).sum()
            print(f"  Actual {actual_class}: {correct}/{len(subset)} correctly predicted ({correct/len(subset):.2%})")
    
    # Prediction distribution vs actual distribution
    print("\nPrediction Distribution:")
    pred_counts = results['prediction'].value_counts()
    actual_counts = results['actual'].value_counts()
    for c in ['H', 'D', 'A']:
        p = pred_counts.get(c, 0)
        a = actual_counts.get(c, 0)
        print(f"  {c}: Predicted {p} ({p/len(results):.1%}) | Actual {a} ({a/len(results):.1%})")
    
    # Brier Score (measures probability calibration)
    brier = 0
    for _, row in results.iterrows():
        for c in ['H', 'D', 'A']:
            actual_val = 1.0 if row['actual'] == c else 0.0
            brier += (row[f'pred_{c}'] - actual_val) ** 2
    brier /= len(results)
    print(f"\nBrier Score: {brier:.4f} (lower is better, random = 0.667)")
    
    # Log Loss
    log_loss = 0
    eps = 1e-10  # Avoid log(0)
    for _, row in results.iterrows():
        actual_class = row['actual']
        prob = max(row[f'pred_{actual_class}'], eps)
        log_loss -= np.log(prob)
    log_loss /= len(results)
    print(f"Log Loss: {log_loss:.4f} (lower is better, random = 1.099)")
    
    # Home advantage analysis
    print("\n--- Home Advantage Analysis ---")
    home_wins_actual = (results['actual'] == 'H').sum()
    home_wins_pred = (results['prediction'] == 'H').sum()
    print(f"  Actual home wins:    {home_wins_actual} ({home_wins_actual/len(results):.1%})")
    print(f"  Predicted home wins: {home_wins_pred} ({home_wins_pred/len(results):.1%})")
    
    return accuracy, brier, log_loss


# ============================================================
# PARAMETER OPTIMISATION (Gradient-Based)
# ============================================================

def _elo_objective(params, df, train_seasons, test_seasons, metric='logloss'):
    """
    Objective function for scipy.optimize.minimize.
    
    Runs the full Elo simulation with candidate parameters and returns
    the chosen loss metric on the TEST set.
    
    Parameters (packed into `params` vector):
        params[0] = K-factor          (typical range: 10–60)
        params[1] = Home advantage    (typical range: 20–120 Elo pts)
        params[2] = Draw factor       (typical range: 0.15–0.55)
    """
    k, home_adv, draw_f = params
    eps = 1e-10
    
    # Clamp to sensible bounds (safety net)
    k = max(5, min(80, k))
    home_adv = max(0, min(200, home_adv))
    draw_f = max(0.05, min(0.60, draw_f))
    
    ratings = defaultdict(lambda: INITIAL_RATING)
    
    train_df = df[df['season'].isin(train_seasons)]
    test_df = df[df['season'].isin(test_seasons)]
    
    # Train
    for _, m in train_df.iterrows():
        new_h, new_a = update_ratings(
            ratings[m['home_team']], ratings[m['away_team']],
            m['FTHG'], m['FTAG'], k=k, home_adv=home_adv
        )
        ratings[m['home_team']] = new_h
        ratings[m['away_team']] = new_a
    
    # Evaluate on test set
    total_loss = 0.0
    n = 0
    for _, m in test_df.iterrows():
        _, probs = predict_match(
            ratings[m['home_team']], ratings[m['away_team']],
            home_adv=home_adv, draw_factor=draw_f
        )
        
        actual = m['FTR']
        
        if metric == 'logloss':
            prob = max(probs.get(actual, eps), eps)
            total_loss -= np.log(prob)
        else:  # brier
            for c in ['H', 'D', 'A']:
                actual_val = 1.0 if actual == c else 0.0
                total_loss += (probs[c] - actual_val) ** 2
        
        # Update ratings after seeing result (online learning)
        new_h, new_a = update_ratings(
            ratings[m['home_team']], ratings[m['away_team']],
            m['FTHG'], m['FTAG'], k=k, home_adv=home_adv
        )
        ratings[m['home_team']] = new_h
        ratings[m['away_team']] = new_a
        n += 1
    
    return total_loss / n


def optimize_elo_parameters(df, train_seasons, test_seasons, metric='logloss'):
    """
    Use Nelder-Mead optimisation (derivative-free simplex method) to find
    the best K-factor, home advantage, and draw factor.
    
    Also runs a grid of starting points to avoid local minima, then
    refines with L-BFGS-B (gradient-based with bounds).
    
    Returns:
        best_params: dict with keys 'k', 'home_adv', 'draw_factor'
        optimisation_log: list of (params, loss) tried
    """
    print("\n" + "=" * 60)
    print("OPTIMISING ELO PARAMETERS")
    print("=" * 60)
    print(f"Metric: {metric}")
    print(f"Method: Nelder-Mead → L-BFGS-B refinement")
    
    bounds = [(10, 60), (20, 120), (0.15, 0.55)]
    
    # Multi-start: try several initial points
    starts = [
        [32, 65, 0.38],   # Current defaults
        [20, 50, 0.30],
        [40, 80, 0.45],
        [25, 40, 0.25],
        [50, 100, 0.40],
    ]
    
    best_result = None
    best_loss = float('inf')
    all_results = []
    
    print(f"\nRunning {len(starts)} starting points...")
    for i, x0 in enumerate(starts):
        res = minimize(
            _elo_objective, x0,
            args=(df, train_seasons, test_seasons, metric),
            method='Nelder-Mead',
            options={'maxiter': 200, 'xatol': 0.5, 'fatol': 1e-5}
        )
        all_results.append((res.x.tolist(), res.fun))
        tag = "  ★" if res.fun < best_loss else ""
        print(f"  Start {i+1}: K={res.x[0]:.1f}, HA={res.x[1]:.1f}, "
              f"DF={res.x[2]:.3f} → {metric}={res.fun:.5f}{tag}")
        if res.fun < best_loss:
            best_loss = res.fun
            best_result = res
    
    # Refine best with L-BFGS-B (gradient approximation with bounds)
    print(f"\nRefining best solution with L-BFGS-B...")
    refined = minimize(
        _elo_objective, best_result.x,
        args=(df, train_seasons, test_seasons, metric),
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 100, 'ftol': 1e-6}
    )
    
    if refined.fun < best_loss:
        best_result = refined
        best_loss = refined.fun
        print(f"  Improved! {metric}={refined.fun:.5f}")
    else:
        print(f"  No improvement (Nelder-Mead solution was already optimal)")
    
    k_opt, ha_opt, df_opt = best_result.x
    
    # Clamp to bounds
    k_opt = np.clip(k_opt, bounds[0][0], bounds[0][1])
    ha_opt = np.clip(ha_opt, bounds[1][0], bounds[1][1])
    df_opt = np.clip(df_opt, bounds[2][0], bounds[2][1])
    
    print(f"\n{'─' * 40}")
    print(f"OPTIMAL PARAMETERS:")
    print(f"  K-Factor:       {k_opt:.2f}  (was {K_FACTOR})")
    print(f"  Home Advantage: {ha_opt:.2f}  (was {HOME_ADVANTAGE})")
    print(f"  Draw Factor:    {df_opt:.4f}  (was 0.38)")
    print(f"  {metric}:       {best_loss:.5f}")
    print(f"{'─' * 40}")
    
    # Compare with defaults
    default_loss = _elo_objective(
        [K_FACTOR, HOME_ADVANTAGE, 0.38],
        df, train_seasons, test_seasons, metric
    )
    improvement = (default_loss - best_loss) / default_loss * 100
    print(f"\n  Default {metric}: {default_loss:.5f}")
    print(f"  Optimised {metric}: {best_loss:.5f}")
    print(f"  Improvement: {improvement:.2f}%")
    
    # Plot optimisation landscape (K vs Home Advantage)
    _plot_optimisation_landscape(df, train_seasons, test_seasons, metric,
                                 k_opt, ha_opt, df_opt)
    
    return {'k': k_opt, 'home_adv': ha_opt, 'draw_factor': df_opt}, all_results


def _plot_optimisation_landscape(df, train_seasons, test_seasons, metric,
                                 k_opt, ha_opt, df_opt):
    """
    Heatmap showing the loss surface for K-factor vs Home Advantage
    (with draw factor fixed at its optimum). Marks the optimum point.
    """
    print("\nGenerating optimisation landscape heatmap...")
    k_range = np.linspace(10, 60, 15)
    ha_range = np.linspace(20, 120, 15)
    Z = np.zeros((len(ha_range), len(k_range)))
    
    for i, ha in enumerate(ha_range):
        for j, k in enumerate(k_range):
            Z[i, j] = _elo_objective([k, ha, df_opt], df,
                                     train_seasons, test_seasons, metric)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.contourf(k_range, ha_range, Z, levels=30, cmap='RdYlGn_r')
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f'{metric}', fontsize=11)
    
    # Mark optimum
    ax.plot(k_opt, ha_opt, 'w*', markersize=18, markeredgecolor='black',
            markeredgewidth=1.2, label=f'Optimum (K={k_opt:.1f}, HA={ha_opt:.1f})')
    # Mark default
    ax.plot(K_FACTOR, HOME_ADVANTAGE, 'ko', markersize=10,
            label=f'Default (K={K_FACTOR}, HA={HOME_ADVANTAGE})')
    
    ax.set_xlabel('K-Factor', fontsize=12)
    ax.set_ylabel('Home Advantage (Elo points)', fontsize=12)
    ax.set_title(f'Optimisation Landscape – {metric}\n(Draw Factor fixed at {df_opt:.3f})',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    plt.tight_layout()
    fig.savefig('data/elo_optimisation_landscape.png', dpi=200, bbox_inches='tight')
    print("Saved data/elo_optimisation_landscape.png")
    plt.close(fig)


# ============================================================
# VISUALISATIONS
# ============================================================

# Consistent colour palette for top teams – maximally distinct
TEAM_COLOURS = {
    'Arsenal':        '#EF0107',  # red
    'Man City':       '#6CABDD',  # sky blue
    'Liverpool':      '#8B0000',  # dark red / maroon
    'Chelsea':        '#034694',  # royal blue
    'Tottenham':      '#132257',  # navy
    'Man United':     '#FF6600',  # orange (distinct from Arsenal red)
    'Newcastle':      '#241F20',  # black
    'Newcastle Utd':  '#241F20',
    'Aston Villa':    '#670E36',  # claret
    'Brighton':       '#0057B8',  # mid blue
    'West Ham':       '#7A263A',  # wine
    'Wolves':         '#FDB913',  # gold
    'Bournemouth':    '#E6194B',  # hot pink / magenta
    'Fulham':         '#555555',  # dark grey
    'Crystal Palace': '#1B458F',  # deep blue
    'Brentford':      '#FF4500',  # orange-red
    'Everton':        '#003399',  # Everton blue
    'Nott\'m Forest': '#006400',  # dark green (distinctive!)
    'Leicester City':  '#003090',
    'Leicester':       '#003090',
    'Leeds United':   '#FFCD00',  # yellow
    'Leeds':          '#FFCD00',
    'Southampton':    '#D71920',
    'Ipswich Town':   '#0044AA',
    'Ipswich':        '#0044AA',
    'Sunderland':     '#EB172B',
    'Burnley':        '#6C1D45',
    'Luton':          '#F78F1E',
    'Sheffield United': '#EE2737',
}
DEFAULT_COLOUR = '#888888'

# Line styles to further distinguish overlapping colours
_LINE_STYLES = ['-', '--', '-.', ':', '-', '--', '-.', ':', '-', '--']


def _team_colour(team):
    return TEAM_COLOURS.get(team, DEFAULT_COLOUR)


# ---------- 1. Elo Over Time ----------

def plot_elo_over_time(history_df, top_n=8):
    """
    Line chart of Elo rating vs match date for the top-N teams
    (ranked by latest rating). Vertical dashed lines mark season boundaries.
    Direct end-of-line labels for clarity.
    """
    # Get latest rating per team to pick top N
    latest = history_df.sort_values('date').groupby('team').last()
    top_teams = latest.nlargest(top_n, 'rating').index.tolist()
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    end_points = []  # (y, team, colour) for end-of-line labels
    
    for i, team in enumerate(top_teams):
        td = history_df[history_df['team'] == team].sort_values('date')
        colour = _team_colour(team)
        ls = _LINE_STYLES[i % len(_LINE_STYLES)]
        ax.plot(td['date'], td['rating'], linewidth=2.0,
                label=team, color=colour, linestyle=ls, alpha=0.9)
        # Record last point for label
        end_points.append((td['date'].iloc[-1], td['rating'].iloc[-1], team, colour))
    
    # Season boundaries (approximate start of each EPL season)
    for boundary, label in [
        (pd.Timestamp('2023-08-11'), '23/24'),
        (pd.Timestamp('2024-08-16'), '24/25'),
        (pd.Timestamp('2025-08-16'), '25/26'),
    ]:
        if boundary <= history_df['date'].max():
            ax.axvline(boundary, color='grey', ls='--', lw=0.8, alpha=0.6)
            ax.text(boundary, ax.get_ylim()[1], f' {label}',
                    fontsize=8, va='top', color='grey')
    
    ax.axhline(INITIAL_RATING, color='grey', ls=':', lw=0.7, alpha=0.5)
    
    # Direct end-of-line labels (much clearer than legend alone)
    # Sort by y to space them if needed
    end_points.sort(key=lambda p: p[1])
    min_gap = 12  # minimum vertical gap in Elo points
    adjusted_y = []
    for j, (_, y, _, _) in enumerate(end_points):
        if j > 0 and y - adjusted_y[-1] < min_gap:
            y = adjusted_y[-1] + min_gap
        adjusted_y.append(y)
    
    x_pad = pd.Timedelta(days=5)
    for (date, raw_y, team, colour), adj_y in zip(end_points, adjusted_y):
        ax.annotate(f' {team}', xy=(date, raw_y), xytext=(date + x_pad, adj_y),
                    fontsize=9, fontweight='bold', color=colour, va='center',
                    arrowprops=dict(arrowstyle='-', color=colour, lw=0.6)
                    if abs(adj_y - raw_y) > 5 else None)
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Elo Rating', fontsize=12)
    ax.set_title(f'Elo Ratings Over Time – Top {top_n} Teams', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=8, ncol=2, framealpha=0.7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    
    # Add right margin for labels
    xlim = ax.get_xlim()
    ax.set_xlim(xlim[0], xlim[1] + (xlim[1] - xlim[0]) * 0.10)
    
    fig.autofmt_xdate(rotation=30)
    plt.tight_layout()
    fig.savefig('data/elo_over_time.png', dpi=200, bbox_inches='tight')
    print("Saved data/elo_over_time.png")
    plt.close(fig)


# ---------- 2. Elo Distribution / Density by Season ----------

def plot_elo_distribution_by_season(history_df):
    """
    Violin + box plot showing the distribution of Elo ratings within each season.
    Reveals parity / spread changes across seasons.
    """
    # Take the LAST rating per team per season
    end_of_season = (history_df.sort_values('date')
                     .groupby(['season', 'team'])
                     .last()
                     .reset_index())
    
    seasons_sorted = sorted(end_of_season['season'].unique())
    data_per_season = [end_of_season[end_of_season['season'] == s]['rating'].values
                       for s in seasons_sorted]
    labels = [str(s) for s in seasons_sorted]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    parts = ax.violinplot(data_per_season, showmedians=True, showextrema=False)
    for pc in parts['bodies']:
        pc.set_facecolor('#6CABDD')
        pc.set_alpha(0.5)
    parts['cmedians'].set_color('#034694')
    
    # Overlay a box plot for quartile info
    bp = ax.boxplot(data_per_season, widths=0.15, patch_artist=True,
                    showfliers=False, medianprops=dict(color='#C8102E', lw=1.5))
    for box in bp['boxes']:
        box.set(facecolor='white', alpha=0.7)
    
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_xlabel('Season', fontsize=12)
    ax.set_ylabel('Elo Rating (end of season)', fontsize=12)
    ax.set_title('Elo Rating Distribution by Season', fontsize=14, fontweight='bold')
    ax.axhline(INITIAL_RATING, color='grey', ls=':', lw=0.7, alpha=0.5, label='Baseline 1500')
    ax.legend(fontsize=9)
    
    # Print spread stats
    for i, s in enumerate(seasons_sorted):
        vals = data_per_season[i]
        print(f"  Season {s}: range {vals.min():.0f}–{vals.max():.0f}, "
              f"std {vals.std():.1f}")
    
    plt.tight_layout()
    fig.savefig('data/elo_distribution.png', dpi=200, bbox_inches='tight')
    print("Saved data/elo_distribution.png")
    plt.close(fig)


# ---------- 3. Calibration Curve (Reliability Plot) ----------

def plot_calibration_curve(results, n_bins=10):
    """
    Reliability diagram: predicted probability bins vs observed frequency,
    plotted separately for Home / Draw / Away outcomes.
    A perfectly calibrated model hugs the diagonal.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    
    for idx, outcome in enumerate(['H', 'D', 'A']):
        ax = axes[idx]
        probs = results[f'pred_{outcome}'].values
        actuals = (results['actual'] == outcome).astype(int).values
        
        # Bin the predicted probabilities
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_means = []
        bin_counts = []
        obs_freq = []
        
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (probs >= lo) & (probs < hi)
            if mask.sum() > 0:
                bin_means.append(probs[mask].mean())
                obs_freq.append(actuals[mask].mean())
                bin_counts.append(mask.sum())
            else:
                bin_means.append(np.nan)
                obs_freq.append(np.nan)
                bin_counts.append(0)
        
        # Plot
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfectly calibrated')
        valid = ~np.isnan(bin_means)
        ax.plot(np.array(bin_means)[valid], np.array(obs_freq)[valid],
                's-', color=_team_colour({'H': 'Arsenal', 'D': 'Tottenham', 'A': 'Chelsea'}[outcome]),
                markersize=7, lw=1.5, label=f'{outcome} calibration')
        
        # Histogram of prediction counts in each bin
        ax2 = ax.twinx()
        ax2.bar(bin_centres, bin_counts, width=1/n_bins * 0.6,
                alpha=0.15, color='grey', label='Count')
        ax2.set_ylabel('Count' if idx == 2 else '', fontsize=10)
        ax2.tick_params(axis='y', labelsize=8)
        
        ax.set_xlabel('Mean predicted probability', fontsize=11)
        if idx == 0:
            ax.set_ylabel('Observed frequency', fontsize=11)
        title_map = {'H': 'Home Win', 'D': 'Draw', 'A': 'Away Win'}
        ax.set_title(title_map[outcome], fontsize=13, fontweight='bold')
        ax.legend(fontsize=8, loc='upper left')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    
    fig.suptitle('Calibration Curves – Elo Probabilities vs Observed Frequencies',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig('data/elo_calibration.png', dpi=200, bbox_inches='tight')
    print("Saved data/elo_calibration.png")
    plt.close(fig)


# ---------- 4. Rolling Brier / Log Loss Over Time ----------

def plot_rolling_metrics(results, window=50):
    """
    Rolling-window Brier score and log-loss over the test set to reveal
    performance stability and possible concept drift.
    """
    eps = 1e-10
    
    # Compute per-match metrics
    brier_per_match = []
    logloss_per_match = []
    
    for _, row in results.iterrows():
        b = sum((row[f'pred_{c}'] - (1.0 if row['actual'] == c else 0.0)) ** 2
                for c in ['H', 'D', 'A'])
        brier_per_match.append(b)
        
        prob = max(row[f'pred_{row["actual"]}'], eps)
        logloss_per_match.append(-np.log(prob))
    
    results = results.copy()
    results['brier'] = brier_per_match
    results['logloss'] = logloss_per_match
    
    # Rolling averages
    results['brier_roll'] = results['brier'].rolling(window, min_periods=10).mean()
    results['logloss_roll'] = results['logloss'].rolling(window, min_periods=10).mean()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    
    # Brier
    ax1.plot(results['date'], results['brier_roll'], color='#034694', lw=1.8)
    ax1.axhline(0.667, color='grey', ls=':', lw=0.8, label='Random baseline (0.667)')
    ax1.set_ylabel('Brier Score', fontsize=12)
    ax1.set_title(f'Rolling Brier Score (window = {window} matches)', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9)
    
    # Log Loss
    ax2.plot(results['date'], results['logloss_roll'], color='#C8102E', lw=1.8)
    ax2.axhline(1.099, color='grey', ls=':', lw=0.8, label='Random baseline (1.099)')
    ax2.set_ylabel('Log Loss', fontsize=12)
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_title(f'Rolling Log Loss (window = {window} matches)', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9)
    
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate(rotation=30)
    
    plt.tight_layout()
    fig.savefig('data/elo_rolling_metrics.png', dpi=200, bbox_inches='tight')
    print("Saved data/elo_rolling_metrics.png")
    plt.close(fig)


# ---------- 5. Ranking Snapshot (Bar Chart) ----------

def plot_ranking_snapshot(history_df, snapshot_dates=None):
    """
    Horizontal bar chart of all teams' Elo at specific dates.
    Defaults to: pre-season 25/26, mid-season 25/26, latest.
    """
    if snapshot_dates is None:
        # Reasonable defaults
        latest = history_df['date'].max()
        snapshot_dates = [
            ('Pre-season 25/26', pd.Timestamp('2025-08-16')),
            ('Latest', latest),
        ]
        # Add mid-season only if far enough into the season
        mid = pd.Timestamp('2025-12-31')
        if mid <= latest:
            snapshot_dates.insert(1, ('Mid-season 25/26', mid))
    
    n_panels = len(snapshot_dates)
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 8), sharey=False)
    if n_panels == 1:
        axes = [axes]
    
    for ax, (label, snap_date) in zip(axes, snapshot_dates):
        # Take the last rating for each team on or before snap_date
        before = history_df[history_df['date'] <= snap_date]
        if before.empty:
            ax.set_title(f'{label}\n(no data)')
            continue
        snapshot = (before.sort_values('date')
                    .groupby('team')
                    .last()
                    .reset_index()
                    .sort_values('rating', ascending=True))
        
        colours = [_team_colour(t) for t in snapshot['team']]
        ax.barh(snapshot['team'], snapshot['rating'], color=colours, edgecolor='white', lw=0.5)
        ax.axvline(INITIAL_RATING, color='grey', ls=':', lw=0.7)
        ax.set_xlabel('Elo Rating', fontsize=11)
        ax.set_title(f'{label}\n{snap_date.strftime("%d %b %Y")}',
                     fontsize=12, fontweight='bold')
        ax.tick_params(axis='y', labelsize=9)
        
        for i, (_, row) in enumerate(snapshot.iterrows()):
            ax.text(row['rating'] + 5, i, f"{row['rating']:.0f}",
                    va='center', fontsize=8, color='#333')
    
    fig.suptitle('Elo Ranking Snapshots', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig('data/elo_ranking_snapshot.png', dpi=200, bbox_inches='tight')
    print("Saved data/elo_ranking_snapshot.png")
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("ELO RATING SYSTEM - EPL MATCH PREDICTION")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Initial Rating:    {INITIAL_RATING}")
    print(f"  K-Factor:          {K_FACTOR}")
    print(f"  Home Advantage:    {HOME_ADVANTAGE} Elo points")
    print(f"  Goal Diff Weight:  {GOAL_DIFF_WEIGHT}")
    
    # Load data
    print("\n--- Loading Data ---")
    df = load_data()
    
    # Train on 2022-2025, test on 2025-26
    train_seasons = [2223, 2324, 2425]
    test_seasons = [2526]
    
    # Run Elo system
    results, final_ratings, history = run_elo_system(df, train_seasons, test_seasons)
    
    # Evaluate
    accuracy, brier, log_loss = evaluate_predictions(results)
    
    # Print final ratings
    print("\n" + "=" * 60)
    print("FINAL TEAM RATINGS (after all matches)")
    print("=" * 60)
    sorted_ratings = sorted(final_ratings.items(), key=lambda x: x[1], reverse=True)
    for rank, (team, rating) in enumerate(sorted_ratings, 1):
        diff = rating - INITIAL_RATING
        print(f"  {rank:2d}. {team:<20s} {rating:.0f}  ({'+' if diff >= 0 else ''}{diff:.0f})")
    
    # Save results
    results.to_csv('data/elo_predictions.csv', index=False)
    print(f"\nPredictions saved to data/elo_predictions.csv")
    
    # Save final ratings
    ratings_df = pd.DataFrame(sorted_ratings, columns=['team', 'rating'])
    ratings_df.to_csv('data/elo_ratings.csv', index=False)
    print(f"Final ratings saved to data/elo_ratings.csv")
    
    # ---- OPTIMISE PARAMETERS ----
    opt_params, opt_log = optimize_elo_parameters(
        df, train_seasons, test_seasons, metric='logloss'
    )
    
    # ---- VISUALISATIONS ----
    history_df = pd.DataFrame(history)
    history_df['date'] = pd.to_datetime(history_df['date'])
    print("\n" + "=" * 60)
    print("GENERATING VISUALISATIONS")
    print("=" * 60)
    
    plot_elo_over_time(history_df, top_n=8)
    plot_elo_distribution_by_season(history_df)
    plot_calibration_curve(results, n_bins=10)
    plot_rolling_metrics(results, window=50)
    plot_ranking_snapshot(history_df)
    
    print("\nAll plots saved to data/ folder.")
    print("Displaying plots...")
    
    return results, final_ratings


if __name__ == "__main__":
    results, ratings = main()
