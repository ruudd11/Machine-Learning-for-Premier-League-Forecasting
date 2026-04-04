"""
Feature engineering service.

Builds the feature matrices used by all ML models, pulling data from the database
instead of CSV files.
"""

import numpy as np
import pandas as pd
from apps.matches.models import Match


def get_match_dataframe(season_codes=None):
    """Pull match data from DB into a pandas DataFrame for model training."""
    qs = Match.objects.select_related('home_team', 'away_team', 'season').filter(
        result__in=['H', 'D', 'A'],
        home_goals__isnull=False,
    ).order_by('date')

    if season_codes:
        qs = qs.filter(season__code__in=season_codes)

    records = []
    for m in qs.iterator():
        records.append({
            'date': m.date,
            'home_team': m.home_team.name,
            'away_team': m.away_team.name,
            'home_goals': m.home_goals,
            'away_goals': m.away_goals,
            'result': m.result,
            'home_xg': m.home_xg,
            'away_xg': m.away_xg,
            'home_formation': m.home_formation,
            'away_formation': m.away_formation,
            'season': m.season.code,
            'week': m.week,
        })

    return pd.DataFrame(records)


def compute_team_form(df, team, date, n=5):
    """Compute recent form features for a team before a given date."""
    team_matches = df[
        ((df['home_team'] == team) | (df['away_team'] == team)) &
        (df['date'] < date)
    ].tail(n)

    if len(team_matches) == 0:
        return {
            'form_points': 0, 'form_goals_for': 0, 'form_goals_against': 0,
            'form_wins': 0, 'form_draws': 0, 'form_losses': 0,
        }

    points, gf, ga, wins, draws, losses = 0, 0, 0, 0, 0, 0
    for _, m in team_matches.iterrows():
        is_home = m['home_team'] == team
        if is_home:
            gf += m['home_goals']
            ga += m['away_goals']
            if m['result'] == 'H':
                points += 3; wins += 1
            elif m['result'] == 'D':
                points += 1; draws += 1
            else:
                losses += 1
        else:
            gf += m['away_goals']
            ga += m['home_goals']
            if m['result'] == 'A':
                points += 3; wins += 1
            elif m['result'] == 'D':
                points += 1; draws += 1
            else:
                losses += 1

    return {
        'form_points': points,
        'form_goals_for': gf,
        'form_goals_against': ga,
        'form_wins': wins,
        'form_draws': draws,
        'form_losses': losses,
    }


def build_feature_matrix(df, feature_set='standard', n_form=5):
    """Build feature matrix from match DataFrame.

    feature_set: 'basic', 'standard', 'advanced', 'full'
    """
    features = []
    labels = []

    for idx, row in df.iterrows():
        home_form = compute_team_form(df, row['home_team'], row['date'], n_form)
        away_form = compute_team_form(df, row['away_team'], row['date'], n_form)

        feat = {
            'home_form_points': home_form['form_points'],
            'home_form_gf': home_form['form_goals_for'],
            'home_form_ga': home_form['form_goals_against'],
            'away_form_points': away_form['form_points'],
            'away_form_gf': away_form['form_goals_for'],
            'away_form_ga': away_form['form_goals_against'],
            'form_points_diff': home_form['form_points'] - away_form['form_points'],
            'form_gd_diff': (
                (home_form['form_goals_for'] - home_form['form_goals_against']) -
                (away_form['form_goals_for'] - away_form['form_goals_against'])
            ),
        }

        if feature_set in ('standard', 'advanced', 'full'):
            # Head-to-head
            h2h = df[
                (
                    ((df['home_team'] == row['home_team']) & (df['away_team'] == row['away_team'])) |
                    ((df['home_team'] == row['away_team']) & (df['away_team'] == row['home_team']))
                ) &
                (df['date'] < row['date'])
            ].tail(5)

            h2h_home_wins = len(h2h[
                ((h2h['home_team'] == row['home_team']) & (h2h['result'] == 'H')) |
                ((h2h['away_team'] == row['home_team']) & (h2h['result'] == 'A'))
            ])
            feat['h2h_home_wins'] = h2h_home_wins
            feat['h2h_matches'] = len(h2h)

            # xG if available
            if pd.notna(row.get('home_xg')) and pd.notna(row.get('away_xg')):
                feat['home_xg'] = row['home_xg']
                feat['away_xg'] = row['away_xg']
                feat['xg_diff'] = row['home_xg'] - row['away_xg']

        if feature_set in ('advanced', 'full'):
            feat['home_win_rate'] = home_form['form_wins'] / max(1, sum([
                home_form['form_wins'], home_form['form_draws'], home_form['form_losses']
            ]))
            feat['away_win_rate'] = away_form['form_wins'] / max(1, sum([
                away_form['form_wins'], away_form['form_draws'], away_form['form_losses']
            ]))

        features.append(feat)
        labels.append(row['result'])

    X = pd.DataFrame(features).fillna(0)
    y = np.array(labels)
    return X, y
