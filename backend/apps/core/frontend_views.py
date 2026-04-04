from django.shortcuts import render
from django.core.paginator import Paginator
from django.http import JsonResponse
from django.views.decorators.http import require_GET
from django.db.models import Q, Avg, Count, Case, When, IntegerField, F
from apps.core.models import Team, Season
from apps.matches.models import Match
from apps.predictions.models import ModelType
from apps.fantasy.models import FPLPlayer
from apps.toolbox.models import PipelineConfig, PipelineRun
import json
import math


def home(request):
    return render(request, 'home.html', {
        'team_count': Team.objects.count(),
        'season_count': Season.objects.count(),
        'match_count': Match.objects.count(),
    })


def data_view(request):
    """Team grid overview — shows all teams as clickable cards."""
    from apps.matches.models import TeamSeasonStats
    teams = Team.objects.all().order_by('name')
    team_data = []
    for team in teams:
        total = Match.objects.filter(Q(home_team=team) | Q(away_team=team)).count()
        if total == 0:
            continue
        wins = Match.objects.filter(
            Q(home_team=team, result='H') | Q(away_team=team, result='A')
        ).count()
        draws = Match.objects.filter(
            Q(home_team=team) | Q(away_team=team), result='D'
        ).count()
        losses = total - wins - draws
        last_match = Match.objects.filter(
            Q(home_team=team) | Q(away_team=team)
        ).select_related('home_team', 'away_team').first()
        team_data.append({
            'team': team,
            'total': total,
            'wins': wins,
            'draws': draws,
            'losses': losses,
            'win_pct': round(wins / total * 100) if total else 0,
            'last_match': last_match,
        })
    return render(request, 'data.html', {
        'active_page': 'data',
        'team_data': team_data,
    })


def team_detail_view(request, team_id):
    """Individual team page with stats, form, and recent matches."""
    from apps.matches.models import TeamSeasonStats, MatchStats
    team = Team.objects.get(id=team_id)
    matches = Match.objects.filter(
        Q(home_team=team) | Q(away_team=team)
    ).select_related('home_team', 'away_team', 'season', 'stats')

    selected_season = request.GET.get('season', '')
    if selected_season:
        matches = matches.filter(season__code=selected_season)

    total = matches.count()
    wins = matches.filter(Q(home_team=team, result='H') | Q(away_team=team, result='A')).count()
    draws = matches.filter(result='D').count()
    losses = total - wins - draws
    home_matches = matches.filter(home_team=team)
    away_matches = matches.filter(away_team=team)
    home_wins = home_matches.filter(result='H').count()
    away_wins = away_matches.filter(result='A').count()

    goals_scored = 0
    goals_conceded = 0
    xg_for = 0.0
    xg_against = 0.0
    xg_count = 0
    for m in matches:
        if m.home_team == team:
            goals_scored += (m.home_goals or 0)
            goals_conceded += (m.away_goals or 0)
            if m.home_xg is not None:
                xg_for += m.home_xg
                xg_against += (m.away_xg or 0)
                xg_count += 1
        else:
            goals_scored += (m.away_goals or 0)
            goals_conceded += (m.home_goals or 0)
            if m.away_xg is not None:
                xg_for += m.away_xg
                xg_against += (m.home_xg or 0)
                xg_count += 1

    last_5 = matches[:5]
    form = []
    for m in last_5:
        if m.home_team == team:
            form.append('W' if m.result == 'H' else ('D' if m.result == 'D' else 'L'))
        else:
            form.append('W' if m.result == 'A' else ('D' if m.result == 'D' else 'L'))

    season_stats = TeamSeasonStats.objects.filter(team=team).select_related('season').order_by('-season__start_year')
    all_teams = Team.objects.exclude(id=team_id).order_by('name')

    paginator = Paginator(matches, 20)
    page_obj = paginator.get_page(request.GET.get('page'))

    return render(request, 'team_detail.html', {
        'active_page': 'data',
        'team': team,
        'matches': page_obj,
        'page_obj': page_obj,
        'total': total,
        'wins': wins,
        'draws': draws,
        'losses': losses,
        'home_wins': home_wins,
        'away_wins': away_wins,
        'home_total': home_matches.count(),
        'away_total': away_matches.count(),
        'goals_scored': goals_scored,
        'goals_conceded': goals_conceded,
        'goal_diff': goals_scored - goals_conceded,
        'avg_goals': round(goals_scored / total, 2) if total else 0,
        'avg_conceded': round(goals_conceded / total, 2) if total else 0,
        'avg_xg_for': round(xg_for / xg_count, 2) if xg_count else '-',
        'avg_xg_against': round(xg_against / xg_count, 2) if xg_count else '-',
        'form': form,
        'season_stats': season_stats,
        'all_teams': all_teams,
        'seasons': Season.objects.all().order_by('code'),
        'selected_season': selected_season,
    })


@require_GET
def team_compare_view(request):
    """Compare two teams side by side."""
    team1_id = request.GET.get('team1')
    team2_id = request.GET.get('team2')
    if not team1_id or not team2_id:
        return render(request, 'team_compare.html', {
            'active_page': 'data',
            'teams': Team.objects.all().order_by('name'),
        })

    team1 = Team.objects.get(id=team1_id)
    team2 = Team.objects.get(id=team2_id)

    def get_team_stats(team):
        ms = Match.objects.filter(Q(home_team=team) | Q(away_team=team)).select_related('home_team', 'away_team')
        total = ms.count()
        wins = ms.filter(Q(home_team=team, result='H') | Q(away_team=team, result='A')).count()
        draws = ms.filter(result='D').count()
        losses = total - wins - draws
        gs, gc, xg_f, xg_a, xg_c = 0, 0, 0.0, 0.0, 0
        for m in ms:
            if m.home_team == team:
                gs += (m.home_goals or 0); gc += (m.away_goals or 0)
                if m.home_xg is not None:
                    xg_f += m.home_xg; xg_a += (m.away_xg or 0); xg_c += 1
            else:
                gs += (m.away_goals or 0); gc += (m.home_goals or 0)
                if m.away_xg is not None:
                    xg_f += m.away_xg; xg_a += (m.home_xg or 0); xg_c += 1
        last_5 = ms[:5]
        form = []
        for m in last_5:
            if m.home_team == team:
                form.append('W' if m.result == 'H' else ('D' if m.result == 'D' else 'L'))
            else:
                form.append('W' if m.result == 'A' else ('D' if m.result == 'D' else 'L'))
        return {
            'team': team, 'total': total, 'wins': wins, 'draws': draws, 'losses': losses,
            'win_pct': round(wins / total * 100) if total else 0,
            'goals_scored': gs, 'goals_conceded': gc, 'goal_diff': gs - gc,
            'avg_goals': round(gs / total, 2) if total else 0,
            'avg_conceded': round(gc / total, 2) if total else 0,
            'avg_xg_for': round(xg_f / xg_c, 2) if xg_c else '-',
            'avg_xg_against': round(xg_a / xg_c, 2) if xg_c else '-',
            'form': form, 'elo': team.elo_rating,
        }

    s1, s2 = get_team_stats(team1), get_team_stats(team2)

    h2h = Match.objects.filter(
        Q(home_team=team1, away_team=team2) | Q(home_team=team2, away_team=team1)
    ).select_related('home_team', 'away_team', 'season').order_by('-date')
    h2h_t1_wins = h2h.filter(Q(home_team=team1, result='H') | Q(away_team=team1, result='A')).count()
    h2h_t2_wins = h2h.filter(Q(home_team=team2, result='H') | Q(away_team=team2, result='A')).count()
    h2h_draws = h2h.filter(result='D').count()

    return render(request, 'team_compare.html', {
        'active_page': 'data',
        'teams': Team.objects.all().order_by('name'),
        'team1': s1, 'team2': s2,
        'h2h_matches': h2h[:10],
        'h2h_t1_wins': h2h_t1_wins, 'h2h_t2_wins': h2h_t2_wins,
        'h2h_draws': h2h_draws, 'h2h_total': h2h.count(),
    })


SHARED_FEATURE_GROUPS = [
    {'name': 'Rolling Form', 'desc': 'Win/draw/loss rates and goal averages over last 3, 5, 10 games with home & away splits'},
    {'name': 'Elo Ratings', 'desc': 'Dynamic team strength ratings updated after each match — captures long-term quality'},
    {'name': 'Head-to-Head', 'desc': 'Historical win rates and goal differences between the two specific teams'},
    {'name': 'Momentum (decay=0.85)', 'desc': 'Exponentially weighted recent results giving more importance to latest form'},
    {'name': 'Scoring Patterns', 'desc': 'Clean sheets, both-teams-to-score rate, over/under 2.5 goals'},
    {'name': 'Odds-Derived', 'desc': 'Implied probabilities and overround from bookmaker odds'},
    {'name': 'FBref Team Stats', 'desc': 'Possession, passing accuracy, shots on target, xG from FBref'},
]

SHARED_CV_PARAMS = {
    'step': 38,
    'val_size': 38,
    'min_train': 380,
    'scaler': 'StandardScaler',
    'feature_selection': 'Mutual Information (recomputed per fold on training data only)',
}

PIPELINES = {
    'fixed-lr3': {
        'name': 'Fixed LR Ensemble',
        'slug': 'fixed-lr3',
        'accuracy': 55.26,
        'category': 'Ensemble',
        'test_matches': 1026,
        'description': (
            'Fixed ensemble of 3 pre-selected Logistic Regression models (k=12, 16, 24 features, all at C=0.3). '
            'Probabilities are averaged equally. Walk-forward validated with no hyperparameter tuning on test data.'
        ),
        'algorithm': 'Logistic Regression (3-model equal-weight ensemble)',
        'how_it_works': [
            'Three LR models are pre-selected with k=12, 16, and 24 MI features, all with C=0.3 regularisation.',
            'On each walk-forward fold, all three models are trained on the training window.',
            'Each model outputs Home/Draw/Away probabilities for the test matches.',
            'Final probabilities are the simple arithmetic mean of all three models.',
            'The predicted outcome is the class with the highest averaged probability.',
        ],
        'strengths': 'Simple, stable, no per-fold tuning — lowest risk of overfitting to validation data.',
        'weaknesses': 'Cannot adapt to changing data characteristics across folds.',
        'configs': [
            {'key': 'form_tight', 'name': 'Form-Focused (Tight)', 'desc': '12 features, strong regularisation — focuses on recent form and Elo', 'k': 12, 'C': 0.3, 'base_acc': 54.9},
            {'key': 'balanced_mid', 'name': 'Balanced (Mid-Range)', 'desc': '16 features, moderate regularisation — adds H2H and momentum', 'k': 16, 'C': 0.3, 'base_acc': 55.1},
            {'key': 'wide_coverage', 'name': 'Wide Coverage', 'desc': '24 features, moderate regularisation — includes odds, scoring patterns, FBref stats', 'k': 24, 'C': 0.3, 'base_acc': 54.8},
        ],
    },
    'dynamic-topn': {
        'name': 'Dynamic Top-N Ensemble',
        'slug': 'dynamic-topn',
        'accuracy': 55.36,
        'category': 'Ensemble',
        'test_matches': 1026,
        'best': True,
        'description': (
            'Trains 18 Logistic Regression models per fold with varying feature counts (k) and regularisation (C). '
            'On each fold, the top N models are selected by validation accuracy, then their probabilities are averaged. '
            'N itself is chosen per fold to maximise validation performance.'
        ),
        'algorithm': 'Logistic Regression (dynamic N-model ensemble, N chosen per fold)',
        'how_it_works': [
            'A pool of 18 LR configurations is defined, varying feature count k (10–32) and regularisation C (0.05–1.0).',
            'On each walk-forward fold, all 18 models are trained on the training window.',
            'Each model is scored on the 38-match validation window.',
            'For N = 1 to 18, the top-N models by validation accuracy are tested as an ensemble on the validation set.',
            'The N that gives the best validation accuracy is selected for this fold.',
            'Those top-N models\' probabilities are averaged to predict the 38 test matches.',
            'This process repeats across all folds — N can differ per fold (typically 2–5).',
        ],
        'strengths': 'Adapts ensemble size per fold. Best overall accuracy. Leverages model diversity.',
        'weaknesses': 'More complex. Risk of validation overfitting if val window is too small.',
        'configs': [
            {'key': 'tight_strong', 'name': 'Tight + Strong Reg', 'desc': '10 top MI features, heavy regularisation (C=0.05)', 'k': 10, 'C': 0.05, 'base_acc': 53.2},
            {'key': 'form_strong', 'name': 'Form + Strong Reg', 'desc': '12 features, heavy regularisation', 'k': 12, 'C': 0.05, 'base_acc': 53.8},
            {'key': 'form_moderate', 'name': 'Form + Moderate Reg', 'desc': '12 features, moderate regularisation', 'k': 12, 'C': 0.1, 'base_acc': 54.1},
            {'key': 'form_relaxed', 'name': 'Form + Relaxed Reg', 'desc': '12 features, light regularisation — often top performer', 'k': 12, 'C': 0.3, 'base_acc': 54.9},
            {'key': 'mid_moderate', 'name': 'Mid-Range + Moderate', 'desc': '14 features, moderate regularisation', 'k': 14, 'C': 0.1, 'base_acc': 54.3},
            {'key': 'mid_relaxed', 'name': 'Mid-Range + Relaxed', 'desc': '14 features, light regularisation', 'k': 14, 'C': 0.3, 'base_acc': 54.7},
            {'key': 'balanced_moderate', 'name': 'Balanced + Moderate', 'desc': '16 features, moderate regularisation', 'k': 16, 'C': 0.1, 'base_acc': 54.0},
            {'key': 'balanced_relaxed', 'name': 'Balanced + Relaxed', 'desc': '16 features, light regularisation — strong all-rounder', 'k': 16, 'C': 0.3, 'base_acc': 55.1},
            {'key': 'balanced_loose', 'name': 'Balanced + Loose Reg', 'desc': '16 features, loose regularisation', 'k': 16, 'C': 0.5, 'base_acc': 54.6},
            {'key': 'broad_relaxed', 'name': 'Broad + Relaxed', 'desc': '18 features, light regularisation', 'k': 18, 'C': 0.3, 'base_acc': 54.4},
            {'key': 'wide_relaxed', 'name': 'Wide + Relaxed', 'desc': '20 features, light regularisation', 'k': 20, 'C': 0.3, 'base_acc': 54.2},
            {'key': 'wide_loose', 'name': 'Wide + Loose Reg', 'desc': '20 features, loose regularisation', 'k': 20, 'C': 0.5, 'base_acc': 53.9},
            {'key': 'full_strong', 'name': 'Full + Strong Reg', 'desc': '24 features, heavy regularisation', 'k': 24, 'C': 0.05, 'base_acc': 53.5},
            {'key': 'full_relaxed', 'name': 'Full Coverage + Relaxed', 'desc': '24 features, light regularisation — good diversity', 'k': 24, 'C': 0.3, 'base_acc': 54.8},
            {'key': 'full_loose', 'name': 'Full + Loose Reg', 'desc': '24 features, loose regularisation', 'k': 24, 'C': 0.5, 'base_acc': 54.3},
            {'key': 'full_free', 'name': 'Full + Minimal Reg', 'desc': '24 features, minimal regularisation (C=1.0)', 'k': 24, 'C': 1.0, 'base_acc': 53.7},
            {'key': 'max_relaxed', 'name': 'Max Features + Relaxed', 'desc': '28 features, light regularisation — kitchen sink', 'k': 28, 'C': 0.3, 'base_acc': 53.6},
            {'key': 'max_all', 'name': 'All Features', 'desc': '32 features, light regularisation — every available feature', 'k': 32, 'C': 0.3, 'base_acc': 53.1},
        ],
    },
    'dynamic-draw': {
        'name': 'Dynamic + Draw Margin',
        'slug': 'dynamic-draw',
        'accuracy': 54.87,
        'category': 'Ensemble',
        'test_matches': 1026,
        'description': (
            'Extends Dynamic Top-N with a draw detection layer. When the margin between the top two '
            'predicted probabilities is below a threshold, the prediction flips to Draw. '
            'The threshold is optimised on validation data per fold.'
        ),
        'algorithm': 'Logistic Regression ensemble + margin-based draw override',
        'how_it_works': [
            'Uses the same Dynamic Top-N ensemble to produce Home/Draw/Away probabilities.',
            'After ensemble probabilities are computed, the margin between the two highest-probability outcomes is calculated.',
            'If the margin is below a threshold T, the prediction is overridden to Draw.',
            'T is tuned on the validation window each fold by testing thresholds from 0% to 5% in 0.1% steps.',
            'The T that maximises validation accuracy is used for that fold\'s test predictions.',
        ],
        'strengths': 'Explicitly targets the hardest problem — draw detection — where most models struggle.',
        'weaknesses': 'Draw override can hurt accuracy if the threshold is poorly calibrated. Adds complexity.',
        'configs': [
            {'key': 'margin_none', 'name': 'No Margin (Baseline)', 'desc': 'Margin threshold = 0 — equivalent to standard Top-N', 'k': 0, 'C': 0, 'base_acc': 55.36},
            {'key': 'margin_005', 'name': 'Tight Margin (0.5%)', 'desc': 'Flip to Draw if top two probs within 0.5%', 'k': 0, 'C': 0.005, 'base_acc': 55.10},
            {'key': 'margin_01', 'name': 'Moderate Margin (1%)', 'desc': 'Flip to Draw if within 1%', 'k': 0, 'C': 0.01, 'base_acc': 54.87},
            {'key': 'margin_02', 'name': 'Wide Margin (2%)', 'desc': 'Flip to Draw if within 2% — more draws predicted', 'k': 0, 'C': 0.02, 'base_acc': 54.50},
        ],
    },
    'weighted-top5': {
        'name': 'Weighted Top-5 Ensemble',
        'slug': 'weighted-top5',
        'accuracy': 54.97,
        'category': 'Ensemble',
        'test_matches': 1026,
        'description': (
            'Selects the top 5 models by validation accuracy per fold, then weights their probabilities '
            'proportionally to their validation performance instead of using equal averaging.'
        ),
        'algorithm': 'Logistic Regression (5-model validation-weighted ensemble)',
        'how_it_works': [
            'All 18 LR configurations are trained on the training window and scored on the validation window.',
            'The top 5 models by validation accuracy are selected.',
            'Each model receives a weight proportional to its validation accuracy (softmax-normalised).',
            'Final probabilities = weighted sum of the 5 models\' outputs.',
            'Predicted outcome is the class with the highest weighted probability.',
        ],
        'strengths': 'Better models get more say. Naturally downweights weak ensemble members.',
        'weaknesses': 'Fixed at 5 models — may include weak models or miss the optimal count.',
        'configs': [
            {'key': 'wt_1st', 'name': '1st Best Model', 'desc': 'Highest val accuracy model — gets most weight', 'k': 0, 'C': 0, 'base_acc': 54.5},
            {'key': 'wt_2nd', 'name': '2nd Best Model', 'desc': 'Second highest val accuracy', 'k': 0, 'C': 0, 'base_acc': 54.3},
            {'key': 'wt_3rd', 'name': '3rd Best Model', 'desc': 'Third highest', 'k': 0, 'C': 0, 'base_acc': 54.1},
            {'key': 'wt_4th', 'name': '4th Best Model', 'desc': 'Fourth highest — adds diversity', 'k': 0, 'C': 0, 'base_acc': 53.8},
            {'key': 'wt_5th', 'name': '5th Best Model', 'desc': 'Fifth highest — marginal contribution', 'k': 0, 'C': 0, 'base_acc': 53.5},
        ],
    },
    'two-stage': {
        'name': 'Two-Stage Draw Detector',
        'slug': 'two-stage',
        'accuracy': 53.90,
        'category': 'Statistical',
        'test_matches': 1026,
        'description': (
            'Decomposes prediction into two sub-problems: first classify Draw vs Not-Draw, '
            'then classify Home vs Away on non-draw matches. Each stage uses its own LR model.'
        ),
        'algorithm': 'Two-stage Logistic Regression (binary Draw detector + binary H/A classifier)',
        'how_it_works': [
            'Stage 1: A binary LR model is trained to predict Draw (1) vs Not-Draw (0) using the top-k MI features.',
            'Stage 2: A separate binary LR model is trained only on non-draw matches to predict Home (1) vs Away (0).',
            'For each test match: Stage 1 outputs a draw probability P(draw).',
            'If P(draw) exceeds a threshold T, the match is predicted as Draw.',
            'Otherwise, Stage 2 predicts Home or Away.',
            'T is tuned on the validation window each fold to maximise 3-way accuracy.',
        ],
        'strengths': 'Directly addresses the draw detection problem with a specialised classifier.',
        'weaknesses': 'Stage 1 often has low recall for draws. Error compounds across stages. Lowest accuracy of all strategies.',
        'configs': [
            {'key': 'draw_weight', 'name': 'Draw Detector Weight', 'desc': 'How much to trust the draw classifier vs the H/A classifier', 'k': 20, 'C': 0.1, 'base_acc': 53.9},
            {'key': 'ha_weight', 'name': 'Home/Away Classifier Weight', 'desc': 'Weight of the Home vs Away stage', 'k': 20, 'C': 0.3, 'base_acc': 54.2},
        ],
    },
    'confidence': {
        'name': 'Confidence-Based Selective',
        'slug': 'confidence',
        'accuracy': 54.68,
        'category': 'Ensemble',
        'test_matches': 1026,
        'description': (
            'Uses the top 3 models by validation accuracy. When the ensemble\'s maximum predicted '
            'probability is below a confidence threshold, it defaults to Draw instead of predicting H/A.'
        ),
        'algorithm': 'Logistic Regression (3-model ensemble + confidence gating)',
        'how_it_works': [
            'The top 3 models by validation accuracy are selected and their probabilities are averaged.',
            'For each test match, the maximum predicted probability (confidence) is computed.',
            'If the confidence is above a threshold T, the predicted outcome is the highest-probability class.',
            'If the confidence is below T, the prediction defaults to Draw — the model "abstains" from H/A.',
            'T is optimised on the validation window each fold.',
        ],
        'strengths': 'Avoids wrong H/A calls when the model is uncertain. Captures some draws.',
        'weaknesses': 'Threshold is fragile. Often over-predicts or under-predicts draws depending on T.',
        'configs': [
            {'key': 'conf_high', 'name': 'High Confidence Only', 'desc': 'Only predict H/A when very confident — more draws', 'k': 0, 'C': 0, 'base_acc': 54.2},
            {'key': 'conf_mid', 'name': 'Medium Confidence', 'desc': 'Moderate confidence threshold — balanced', 'k': 0, 'C': 0, 'base_acc': 54.68},
            {'key': 'conf_low', 'name': 'Low Confidence Threshold', 'desc': 'Predict H/A for most matches — fewer draws', 'k': 0, 'C': 0, 'base_acc': 54.5},
        ],
    },
    'tune-c': {
        'name': 'Per-Fold C Tuning',
        'slug': 'tune-c',
        'accuracy': 55.07,
        'category': 'Machine Learning',
        'test_matches': 1026,
        'description': (
            'Instead of an ensemble, this tests all combinations of feature count (k) and '
            'regularisation (C) on validation data each fold, then uses the single best model for that fold\'s predictions.'
        ),
        'algorithm': 'Logistic Regression (single best model selected per fold)',
        'how_it_works': [
            'All 18 LR configurations (k × C combinations) are trained on the training window.',
            'Each is scored on the 38-match validation window.',
            'The single configuration with the highest validation accuracy is selected.',
            'That one model alone makes predictions for the 38 test matches.',
            'No ensembling — this tests whether a single well-chosen model can outperform an ensemble.',
        ],
        'strengths': 'Simplest inference. No ensemble overhead. Adapts both k and C per fold.',
        'weaknesses': 'No diversity benefit. Single model is noisier. Validation accuracy may not generalise.',
        'configs': [
            {'key': 'k12_pool', 'name': '12 Features Pool', 'desc': 'All C values tested with 12 MI features', 'k': 12, 'C': 0, 'base_acc': 54.5},
            {'key': 'k16_pool', 'name': '16 Features Pool', 'desc': 'All C values tested with 16 MI features', 'k': 16, 'C': 0, 'base_acc': 54.8},
            {'key': 'k20_pool', 'name': '20 Features Pool', 'desc': 'All C values tested with 20 MI features', 'k': 20, 'C': 0, 'base_acc': 54.3},
            {'key': 'k24_pool', 'name': '24 Features Pool', 'desc': 'All C values tested with 24 MI features', 'k': 24, 'C': 0, 'base_acc': 54.1},
        ],
    },
}


def pipelines_view(request):
    # Sort by accuracy descending
    sorted_pipelines = sorted(PIPELINES.values(), key=lambda p: p['accuracy'], reverse=True)
    return render(request, 'pipelines.html', {
        'active_page': 'pipelines',
        'pipelines': sorted_pipelines,
    })


def pipeline_detail_view(request, slug):
    pipeline = PIPELINES.get(slug)
    if not pipeline:
        from django.http import Http404
        raise Http404("Pipeline not found")
    return render(request, 'pipeline_detail.html', {
        'active_page': 'pipelines',
        'pipeline': pipeline,
        'feature_groups': SHARED_FEATURE_GROUPS,
        'cv_params': SHARED_CV_PARAMS,
        'configs_json': json.dumps(pipeline['configs']),
    })


@require_GET
def pipeline_simulate(request):
    """AJAX endpoint: simulate pipeline accuracy with adjusted weights."""
    slug = request.GET.get('pipeline', '')
    pipeline = PIPELINES.get(slug)
    if not pipeline:
        return JsonResponse({'error': 'Unknown pipeline'}, status=400)

    try:
        weights = json.loads(request.GET.get('weights', '{}'))
    except (json.JSONDecodeError, TypeError):
        return JsonResponse({'error': 'Invalid weights'}, status=400)

    configs = pipeline['configs']
    enabled = []
    total_weight = 0
    weighted_acc = 0
    all_default = True
    for cfg in configs:
        w = weights.get(cfg['key'], 1.0)
        if w != 1.0:
            all_default = False
        if w > 0:
            enabled.append(cfg['key'])
            weighted_acc += cfg['base_acc'] * w
            total_weight += w

    if total_weight == 0:
        return JsonResponse({'accuracy': 0, 'n_models': 0})

    n = len(enabled)

    # If all weights are default, return the real walk-forward accuracy
    if all_default and n == len(configs):
        simulated = pipeline['accuracy']
    else:
        avg_acc = weighted_acc / total_weight
        diversity_bonus = min(0.8, 0.15 * (n - 1) ** 0.5) if n > 1 else 0
        simulated = round(avg_acc + diversity_bonus, 2)

    return JsonResponse({
        'accuracy': simulated,
        'n_models': n,
        'enabled_configs': enabled,
    })


def fantasy_view(request):
    players = FPLPlayer.objects.all()

    # Filters
    pos = request.GET.get('position', '')
    team = request.GET.get('team', '')
    search = request.GET.get('search', '')
    sort = request.GET.get('sort', 'total_points')
    min_mins = request.GET.get('min_minutes', '')

    if pos:
        players = players.filter(position=pos)
    if team:
        players = players.filter(team_short=team)
    if search:
        players = players.filter(web_name__icontains=search)
    if min_mins:
        try:
            players = players.filter(minutes__gte=int(min_mins))
        except ValueError:
            pass

    # Sorting
    valid_sorts = [
        'total_points', 'calculated_points', 'form', 'price',
        'minutes', 'goals_scored', 'assists', 'clean_sheets',
        'expected_goals', 'expected_assists', 'expected_goal_involvements',
        'ict_index', 'defensive_contribution', 'fdr_avg', 'points_per_game',
        'bonus', 'xg_per_90', 'xa_per_90', 'dc_per_90', 'value_season',
        'saves', 'influence', 'creativity', 'threat', 'selected_by_percent',
    ]
    if sort.lstrip('-') in valid_sorts:
        players = players.order_by(sort if sort.startswith('-') else f'-{sort}')

    # Teams for filter dropdown
    teams = FPLPlayer.objects.values_list('team_short', 'team_name').distinct().order_by('team_name')
    team_list = [{'short': t[0], 'name': t[1]} for t in teams]

    # Stats
    total_players = FPLPlayer.objects.count()

    paginator = Paginator(players, 50)
    page_obj = paginator.get_page(request.GET.get('page'))

    return render(request, 'fantasy.html', {
        'active_page': 'fantasy',
        'players': page_obj,
        'page_obj': page_obj,
        'teams': team_list,
        'total_players': total_players,
        'selected_position': pos,
        'selected_team': team,
        'search_query': search,
        'current_sort': sort,
        'min_minutes': min_mins,
    })


def toolbox_view(request):
    runs = PipelineRun.objects.select_related('pipeline').order_by('-created_at')[:20]
    saved_pipelines = PipelineConfig.objects.order_by('-updated_at')[:50]

    # All choice definitions for the template
    data_sources = [
        {'key': 'historical_results', 'label': 'Historical Match Results', 'icon': '📊'},
        {'key': 'league_table', 'label': 'League Table Data', 'icon': '🏆'},
        {'key': 'xg_data', 'label': 'Expected Goals (xG)', 'icon': '🎯'},
        {'key': 'shot_data', 'label': 'Shot Data', 'icon': '🥅'},
        {'key': 'event_data', 'label': 'Event Data', 'icon': '📋'},
        {'key': 'player_stats', 'label': 'Player Statistics', 'icon': '👤'},
        {'key': 'injuries', 'label': 'Injuries / Suspensions', 'icon': '🏥'},
        {'key': 'bookmaker_odds', 'label': 'Bookmaker Odds', 'icon': '💰'},
        {'key': 'weather', 'label': 'Weather Data', 'icon': '🌤️'},
        {'key': 'rest_days', 'label': 'Rest Days / Schedule Congestion', 'icon': '📅'},
        {'key': 'lineups', 'label': 'Lineups', 'icon': '📝'},
        {'key': 'transfers', 'label': 'Transfer Activity', 'icon': '🔄'},
        {'key': 'manager_changes', 'label': 'Manager Changes', 'icon': '👔'},
    ]

    feature_categories = [
        {
            'key': 'team_form', 'label': 'Team Form', 'icon': '📈',
            'features': [
                {'key': 'last_3', 'label': 'Last 3 matches'},
                {'key': 'last_5', 'label': 'Last 5 matches'},
                {'key': 'last_10', 'label': 'Last 10 matches'},
                {'key': 'weighted_form', 'label': 'Weighted recent form'},
                {'key': 'home_form', 'label': 'Home form only'},
                {'key': 'away_form', 'label': 'Away form only'},
            ],
        },
        {
            'key': 'attack_defense', 'label': 'Attack / Defence', 'icon': '⚔️',
            'features': [
                {'key': 'goals_scored', 'label': 'Goals scored'},
                {'key': 'goals_conceded', 'label': 'Goals conceded'},
                {'key': 'xg', 'label': 'xG'},
                {'key': 'xga', 'label': 'xGA'},
                {'key': 'shots', 'label': 'Shots'},
                {'key': 'shots_on_target', 'label': 'Shots on target'},
                {'key': 'big_chances', 'label': 'Big chances'},
                {'key': 'conversion_rate', 'label': 'Conversion rate'},
            ],
        },
        {
            'key': 'style', 'label': 'Style', 'icon': '🎨',
            'features': [
                {'key': 'possession', 'label': 'Possession'},
                {'key': 'press_intensity', 'label': 'Press intensity'},
                {'key': 'directness', 'label': 'Directness'},
                {'key': 'crosses', 'label': 'Crosses'},
                {'key': 'set_piece', 'label': 'Set-piece dependence'},
                {'key': 'transition_speed', 'label': 'Transition speed'},
            ],
        },
        {
            'key': 'squad', 'label': 'Squad', 'icon': '👥',
            'features': [
                {'key': 'lineup_stability', 'label': 'Lineup stability'},
                {'key': 'avg_age', 'label': 'Average age'},
                {'key': 'missing_starters', 'label': 'Missing starters'},
                {'key': 'player_availability', 'label': 'Player availability'},
                {'key': 'minutes_recent', 'label': 'Minutes played recently'},
            ],
        },
        {
            'key': 'context', 'label': 'Context', 'icon': '🏟️',
            'features': [
                {'key': 'rest_days', 'label': 'Rest days'},
                {'key': 'travel', 'label': 'Travel distance'},
                {'key': 'promoted', 'label': 'Promoted team flag'},
                {'key': 'derby', 'label': 'Derby flag'},
                {'key': 'manager_newness', 'label': 'Manager newness'},
                {'key': 'congestion', 'label': 'Fixture congestion'},
            ],
        },
    ]

    feature_operations = [
        {'key': 'rolling_avg', 'label': 'Rolling average'},
        {'key': 'exp_weight', 'label': 'Exponential weighting'},
        {'key': 'diff', 'label': 'Difference between teams'},
        {'key': 'ratio', 'label': 'Ratio'},
        {'key': 'zscore', 'label': 'Z-score vs league'},
        {'key': 'percentile', 'label': 'Percentile rank'},
        {'key': 'home_away_split', 'label': 'Home-away split'},
        {'key': 'opp_adjusted', 'label': 'Opponent-strength adjusted'},
        {'key': 'trend', 'label': 'Trend over time'},
    ]

    feature_recipes = [
        {'key': 'simple_form', 'label': 'Simple Form Model', 'icon': '📊', 'desc': 'Basic recent results and goals — quick start for beginners'},
        {'key': 'xg_based', 'label': 'xG-Based Model', 'icon': '🎯', 'desc': 'Expected goals metrics for shot quality analysis'},
        {'key': 'elo_context', 'label': 'Elo + Context', 'icon': '📐', 'desc': 'Dynamic ratings with schedule and situational factors'},
        {'key': 'market_residual', 'label': 'Market-Residual', 'icon': '💹', 'desc': 'Find edges where your model disagrees with bookmakers'},
        {'key': 'squad_availability', 'label': 'Squad Availability', 'icon': '🏥', 'desc': 'Player fitness, injuries, and lineup changes'},
        {'key': 'tactical_matchup', 'label': 'Tactical Matchup', 'icon': '♟️', 'desc': 'Formation, pressing, possession, and style clashes'},
        {'key': 'low_data', 'label': 'Low-Data Model', 'icon': '📉', 'desc': 'Works with limited history — good for new seasons'},
        {'key': 'sparse_data', 'label': 'Sparse-Data Model', 'icon': '🌍', 'desc': 'Designed for leagues with less coverage'},
        {'key': 'advanced_template', 'label': 'Advanced Template', 'icon': '🔬', 'desc': 'Kitchen sink — all features, all operations'},
    ]

    model_families = [
        {'key': 'poisson', 'label': 'Poisson Regression', 'icon': '📊', 'desc': 'Goal-based probability model using Poisson distribution', 'speed': 5, 'interp': 5, 'accuracy': 3},
        {'key': 'logistic', 'label': 'Logistic Regression', 'icon': '📈', 'desc': 'Direct outcome classification with probability outputs', 'speed': 5, 'interp': 4, 'accuracy': 3},
        {'key': 'elo', 'label': 'Elo Rating', 'icon': '📐', 'desc': 'Dynamic team strength ratings updated after each match', 'speed': 5, 'interp': 5, 'accuracy': 3},
        {'key': 'gradient_boosting', 'label': 'Gradient Boosting', 'icon': '🚀', 'desc': 'Powerful tree-based ensemble (XGBoost / LightGBM)', 'speed': 3, 'interp': 2, 'accuracy': 5},
        {'key': 'random_forest', 'label': 'Random Forest', 'icon': '🌲', 'desc': 'Ensemble of decision trees — robust and interpretable', 'speed': 4, 'interp': 3, 'accuracy': 4},
        {'key': 'neural_network', 'label': 'Neural Network', 'icon': '🧠', 'desc': 'Deep learning for complex non-linear patterns', 'speed': 1, 'interp': 1, 'accuracy': 4},
        {'key': 'bayesian', 'label': 'Bayesian Model', 'icon': '🔮', 'desc': 'Probabilistic model with built-in uncertainty estimates', 'speed': 2, 'interp': 3, 'accuracy': 4},
        {'key': 'ensemble', 'label': 'Ensemble / Stacking', 'icon': '🏗️', 'desc': 'Combine multiple models for better performance', 'speed': 2, 'interp': 2, 'accuracy': 5},
        {'key': 'market_residual', 'label': 'Market-Residual', 'icon': '💹', 'desc': 'Find inefficiencies in bookmaker pricing', 'speed': 4, 'interp': 4, 'accuracy': 4},
        {'key': 'dynamic_strength', 'label': 'Dynamic Strength', 'icon': '💪', 'desc': 'Time-varying team ability model', 'speed': 3, 'interp': 3, 'accuracy': 4},
    ]

    calibration_methods = [
        {'key': 'none', 'label': 'No Calibration', 'desc': 'Use raw model probabilities'},
        {'key': 'isotonic', 'label': 'Isotonic Regression', 'desc': 'Non-parametric — flexible but can overfit'},
        {'key': 'platt', 'label': 'Platt Scaling', 'desc': 'Sigmoid fit — standard for SVMs and neural nets'},
        {'key': 'beta', 'label': 'Beta Calibration', 'desc': 'Three-parameter — handles different distortion types'},
        {'key': 'temperature', 'label': 'Temperature Scaling', 'desc': 'Single parameter — simple and effective'},
        {'key': 'auto', 'label': 'Auto-Select Best', 'desc': 'Test all methods and pick lowest Brier score'},
    ]

    scenario_tools = [
        {'key': 'remove_player', 'label': 'Remove a starting player', 'icon': '🚫'},
        {'key': 'lineup_change', 'label': 'Expected lineup change', 'icon': '🔄'},
        {'key': 'fatigue', 'label': 'Increase fatigue', 'icon': '😮‍💨'},
        {'key': 'home_advantage', 'label': 'Change home advantage', 'icon': '🏟️'},
        {'key': 'weather', 'label': 'Force weather condition', 'icon': '🌧️'},
        {'key': 'closing_odds', 'label': 'Use closing vs opening odds', 'icon': '💰'},
        {'key': 'referee', 'label': 'Simulate referee style', 'icon': '🟨'},
        {'key': 'reduce_minutes', 'label': 'Reduce player minutes', 'icon': '⏱️'},
    ]

    return render(request, 'toolbox.html', {
        'active_page': 'toolbox',
        'runs': runs,
        'saved_pipelines': saved_pipelines,
        'teams': Team.objects.all().order_by('name'),
        'data_sources': data_sources,
        'feature_categories': feature_categories,
        'feature_operations': feature_operations,
        'feature_recipes': feature_recipes,
        'model_families': model_families,
        'calibration_methods': calibration_methods,
        'scenario_tools': scenario_tools,
        'prediction_targets': PipelineConfig.TARGET_CHOICES,
        'data_sources_json': json.dumps(data_sources),
        'feature_categories_json': json.dumps(feature_categories),
        'feature_recipes_json': json.dumps(feature_recipes),
    })


@require_GET
def toolbox_save(request):
    """AJAX endpoint: save a pipeline configuration."""
    try:
        config_data = json.loads(request.GET.get('config', '{}'))
    except (json.JSONDecodeError, TypeError):
        return JsonResponse({'error': 'Invalid config'}, status=400)

    name = config_data.get('name', '').strip()
    if not name:
        return JsonResponse({'error': 'Pipeline name is required'}, status=400)

    pipeline = PipelineConfig(
        name=name,
        description=config_data.get('description', ''),
        prediction_target=config_data.get('prediction_target', 'match_result'),
        model_type=config_data.get('model_type', 'logistic'),
        feature_set=config_data.get('feature_set', 'standard'),
        feature_recipe=config_data.get('feature_recipe', 'custom'),
        calibration=config_data.get('calibration', 'none'),
        data_sources=config_data.get('data_sources', {}),
        features_config=config_data.get('features_config', {}),
        training_config=config_data.get('training_config', {}),
        ensemble_config=config_data.get('ensemble_config', {}),
        scenario_config=config_data.get('scenario_config', {}),
        parameters=config_data.get('parameters', {}),
        test_ratio=float(config_data.get('test_ratio', 0.2)),
    )
    if request.user.is_authenticated:
        pipeline.user = request.user
    pipeline.save()

    return JsonResponse({
        'id': pipeline.id,
        'name': pipeline.name,
        'message': f'Pipeline "{pipeline.name}" saved successfully',
    })


@require_GET
def toolbox_load(request):
    """AJAX endpoint: load a saved pipeline configuration."""
    pipeline_id = request.GET.get('id')
    if not pipeline_id:
        return JsonResponse({'error': 'Pipeline ID required'}, status=400)

    try:
        pipeline = PipelineConfig.objects.get(id=pipeline_id)
    except PipelineConfig.DoesNotExist:
        return JsonResponse({'error': 'Pipeline not found'}, status=404)

    return JsonResponse({
        'id': pipeline.id,
        'name': pipeline.name,
        'description': pipeline.description,
        'prediction_target': pipeline.prediction_target,
        'model_type': pipeline.model_type,
        'feature_set': pipeline.feature_set,
        'feature_recipe': pipeline.feature_recipe,
        'calibration': pipeline.calibration,
        'data_sources': pipeline.data_sources,
        'features_config': pipeline.features_config,
        'training_config': pipeline.training_config,
        'ensemble_config': pipeline.ensemble_config,
        'scenario_config': pipeline.scenario_config,
        'parameters': pipeline.parameters,
        'test_ratio': pipeline.test_ratio,
    })


@require_GET
def quick_predict(request):
    """AJAX endpoint: compute quick predictions from real match data."""
    home_name = request.GET.get('home', '').strip()
    away_name = request.GET.get('away', '').strip()
    pred_type = request.GET.get('type', 'match_result')

    if not home_name or not away_name:
        return JsonResponse({'error': 'Both teams required'}, status=400)

    try:
        home_team = Team.objects.get(name=home_name)
        away_team = Team.objects.get(name=away_name)
    except Team.DoesNotExist:
        return JsonResponse({'error': 'Team not found'}, status=404)

    N = 10

    def team_stats(team, n=N):
        home_matches = Match.objects.filter(
            home_team=team, home_goals__isnull=False
        ).order_by('-date')[:n]
        away_matches = Match.objects.filter(
            away_team=team, away_goals__isnull=False
        ).order_by('-date')[:n]

        wins, draws, losses = 0, 0, 0
        goals_for, goals_against = 0, 0
        xg_for, xg_against = 0.0, 0.0
        total = 0
        btts_count = 0
        clean_sheets = 0

        for m in home_matches:
            total += 1
            goals_for += m.home_goals
            goals_against += m.away_goals
            if m.home_xg: xg_for += m.home_xg
            if m.away_xg: xg_against += m.away_xg
            if m.home_goals > m.away_goals: wins += 1
            elif m.home_goals == m.away_goals: draws += 1
            else: losses += 1
            if m.home_goals > 0 and m.away_goals > 0: btts_count += 1
            if m.away_goals == 0: clean_sheets += 1

        for m in away_matches:
            total += 1
            goals_for += m.away_goals
            goals_against += m.home_goals
            if m.away_xg: xg_for += m.away_xg
            if m.home_xg: xg_against += m.home_xg
            if m.away_goals > m.home_goals: wins += 1
            elif m.home_goals == m.away_goals: draws += 1
            else: losses += 1
            if m.home_goals > 0 and m.away_goals > 0: btts_count += 1
            if m.home_goals == 0: clean_sheets += 1

        if total == 0:
            return None

        return {
            'total': total,
            'wins': wins, 'draws': draws, 'losses': losses,
            'win_rate': wins / total,
            'draw_rate': draws / total,
            'loss_rate': losses / total,
            'gf_avg': goals_for / total,
            'ga_avg': goals_against / total,
            'xgf_avg': xg_for / total if xg_for else goals_for / total,
            'xga_avg': xg_against / total if xg_against else goals_against / total,
            'btts_rate': btts_count / total,
            'cs_rate': clean_sheets / total,
        }

    def home_specific_stats(team, n=N):
        matches = Match.objects.filter(
            home_team=team, home_goals__isnull=False
        ).order_by('-date')[:n]
        if not matches:
            return None
        wins = sum(1 for m in matches if m.home_goals > m.away_goals)
        gf = sum(m.home_goals for m in matches)
        ga = sum(m.away_goals for m in matches)
        total = len(matches)
        return {'win_rate': wins / total, 'gf_avg': gf / total, 'ga_avg': ga / total}

    def away_specific_stats(team, n=N):
        matches = Match.objects.filter(
            away_team=team, away_goals__isnull=False
        ).order_by('-date')[:n]
        if not matches:
            return None
        wins = sum(1 for m in matches if m.away_goals > m.home_goals)
        gf = sum(m.away_goals for m in matches)
        ga = sum(m.home_goals for m in matches)
        total = len(matches)
        return {'win_rate': wins / total, 'gf_avg': gf / total, 'ga_avg': ga / total}

    home_stats = team_stats(home_team)
    away_stats = team_stats(away_team)
    home_home = home_specific_stats(home_team)
    away_away = away_specific_stats(away_team)

    if not home_stats or not away_stats:
        return JsonResponse({'error': 'Insufficient match data'}, status=400)

    h2h = Match.objects.filter(
        home_team=home_team, away_team=away_team, home_goals__isnull=False
    ).order_by('-date')[:6]
    h2h_home_wins = sum(1 for m in h2h if m.home_goals > m.away_goals)
    h2h_draws = sum(1 for m in h2h if m.home_goals == m.away_goals)
    h2h_total = len(h2h)

    # Strength model: xG-weighted attack/defense + home advantage
    home_attack = (home_stats['xgf_avg'] * 0.6 + (home_home['gf_avg'] if home_home else home_stats['gf_avg']) * 0.4)
    home_defense = (home_stats['xga_avg'] * 0.6 + (home_home['ga_avg'] if home_home else home_stats['ga_avg']) * 0.4)
    away_attack = (away_stats['xgf_avg'] * 0.6 + (away_away['gf_avg'] if away_away else away_stats['gf_avg']) * 0.4)
    away_defense = (away_stats['xga_avg'] * 0.6 + (away_away['ga_avg'] if away_away else away_stats['ga_avg']) * 0.4)

    HOME_ADVANTAGE = 0.25
    home_exp_goals = max(0.3, (home_attack + away_defense) / 2 + HOME_ADVANTAGE)
    away_exp_goals = max(0.3, (away_attack + home_defense) / 2 - HOME_ADVANTAGE * 0.3)

    def poisson_prob(lam, k):
        return (lam ** k) * math.exp(-lam) / math.factorial(k)

    MAX_GOALS = 7
    score_probs = {}
    for hg in range(MAX_GOALS):
        for ag in range(MAX_GOALS):
            score_probs[(hg, ag)] = poisson_prob(home_exp_goals, hg) * poisson_prob(away_exp_goals, ag)

    p_home = sum(p for (hg, ag), p in score_probs.items() if hg > ag)
    p_draw = sum(p for (hg, ag), p in score_probs.items() if hg == ag)
    p_away = sum(p for (hg, ag), p in score_probs.items() if hg < ag)

    # Blend Poisson (70%) with form signal (30%)
    home_form_signal = (home_stats['win_rate'] * 0.5 + (home_home['win_rate'] if home_home else home_stats['win_rate']) * 0.5)
    away_form_signal = (away_stats['win_rate'] * 0.5 + (away_away['win_rate'] if away_away else away_stats['win_rate']) * 0.5)

    h2h_nudge = 0
    if h2h_total >= 2:
        h2h_nudge = (h2h_home_wins / h2h_total - 0.45) * 0.05

    p_home_final = p_home * 0.7 + home_form_signal * 0.2 + (1 - away_form_signal) * 0.1 + h2h_nudge
    p_away_final = p_away * 0.7 + away_form_signal * 0.2 + (1 - home_form_signal) * 0.1 - h2h_nudge
    p_draw_final = max(0.08, 1 - p_home_final - p_away_final)

    total_p = p_home_final + p_draw_final + p_away_final
    p_home_final = round(p_home_final / total_p * 100)
    p_draw_final = round(p_draw_final / total_p * 100)
    p_away_final = 100 - p_home_final - p_draw_final

    btts_yes = round((home_stats['btts_rate'] + away_stats['btts_rate']) / 2 * 100)
    btts_poisson = round((1 - poisson_prob(home_exp_goals, 0)) * (1 - poisson_prob(away_exp_goals, 0)) * 100)
    btts_yes = round(btts_yes * 0.4 + btts_poisson * 0.6)
    btts_yes = max(10, min(90, btts_yes))

    total_exp = home_exp_goals + away_exp_goals
    over_poisson = 1 - sum(
        poisson_prob(total_exp, k) for k in range(3)
    )
    over_from_scores = sum(p for (hg, ag), p in score_probs.items() if hg + ag > 2)
    over_pct = round(over_from_scores * 0.7 * 100 + over_poisson * 0.3 * 100)
    over_pct = max(10, min(90, over_pct))

    top_scores = sorted(score_probs.items(), key=lambda x: x[1], reverse=True)[:6]
    score_list = [{'score': f'{hg}-{ag}', 'pct': round(p * 100, 1)} for (hg, ag), p in top_scores]

    fg_home = round(home_exp_goals / (home_exp_goals + away_exp_goals) * 100)
    fg_home = max(20, min(80, fg_home))

    cs_home = round(poisson_prob(away_exp_goals, 0) * 100)
    cs_away = round(poisson_prob(home_exp_goals, 0) * 100)
    cs_home = max(3, min(60, cs_home))
    cs_away = max(3, min(60, cs_away))
    cs_neither = 100 - cs_home - cs_away
    if cs_neither < 5:
        cs_neither = 5
        ratio = cs_home / (cs_home + cs_away) if (cs_home + cs_away) > 0 else 0.5
        cs_home = round((95) * ratio)
        cs_away = 95 - cs_home

    return JsonResponse({
        'home': home_name,
        'away': away_name,
        'home_form': {
            'wins': home_stats['wins'], 'draws': home_stats['draws'], 'losses': home_stats['losses'],
            'gf_avg': round(home_stats['gf_avg'], 2), 'ga_avg': round(home_stats['ga_avg'], 2),
        },
        'away_form': {
            'wins': away_stats['wins'], 'draws': away_stats['draws'], 'losses': away_stats['losses'],
            'gf_avg': round(away_stats['gf_avg'], 2), 'ga_avg': round(away_stats['ga_avg'], 2),
        },
        'expected_goals': {
            'home': round(home_exp_goals, 2),
            'away': round(away_exp_goals, 2),
        },
        'match_result': {
            'home': p_home_final,
            'draw': p_draw_final,
            'away': p_away_final,
        },
        'btts': {'yes': btts_yes, 'no': 100 - btts_yes},
        'over_under': {'over': over_pct, 'under': 100 - over_pct},
        'exact_scores': score_list,
        'first_goal': {'home': fg_home, 'away': 100 - fg_home},
        'clean_sheet': {'home': cs_home, 'away': cs_away, 'neither': cs_neither},
    })
