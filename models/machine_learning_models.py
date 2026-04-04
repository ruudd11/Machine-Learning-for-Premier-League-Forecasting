"""
Machine Learning Models for Football Match Prediction
======================================================

This module implements machine learning models for predicting football match outcomes.

Models Implemented:
1. Random Forest - Ensemble of decision trees with feature engineering2. XGBoost - Gradient boosting with regularization
These models build on the statistical models by using more sophisticated
feature engineering and ensemble methods.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import json
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed. Run 'pip install xgboost' to enable.")


# =============================================================================
# Data Loading (reuse from statistical_models)
# =============================================================================

def load_and_prepare_data(data_dir='data', use_updated=True):
    """Load schedule data for all available seasons."""
    if use_updated:
        try:
            all_schedules = pd.read_csv(f'{data_dir}/epl_all_schedule.csv')
            all_schedules['home_goals'] = all_schedules['FTHG']
            all_schedules['away_goals'] = all_schedules['FTAG']
            all_schedules['result'] = all_schedules['FTR']
            all_schedules['home_team'] = all_schedules['home_team'].str.strip()
            all_schedules['away_team'] = all_schedules['away_team'].str.strip()
            print(f"Loaded {len(all_schedules)} matches from MatchHistory data")
            return all_schedules
        except FileNotFoundError:
            print("Updated data not found.")
            return None
    return None


def create_temporal_split(data, test_ratio=0.2):
    """Create train/test split using temporal ordering."""
    data['date'] = pd.to_datetime(data['date'])
    data = data.sort_values('date').reset_index(drop=True)
    split_idx = int(len(data) * (1 - test_ratio))
    train_data = data.iloc[:split_idx].copy()
    test_data = data.iloc[split_idx:].copy()
    return train_data, test_data


# =============================================================================
# Random Forest Model
# =============================================================================

class RandomForestModel:
    """
    Random Forest Classifier for football match prediction.
    
    Uses extensive feature engineering including:
    - Team historical statistics (goals, wins, points)
    - Recent form (last N matches)
    - Head-to-head records
    - Home/away specific performance
    - Goal differences and ratios
    """
    
    def __init__(self, n_estimators=100, max_depth=10, n_recent_matches=10, random_state=42):
        """
        Initialize Random Forest model.
        
        Args:
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of each tree
            n_recent_matches: Number of recent matches for form calculation
            random_state: Random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.n_recent_matches = n_recent_matches
        self.random_state = random_state
        
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.team_stats = {}
        self.feature_names = []
        
    def _calculate_team_stats(self, data):
        """Calculate comprehensive statistics for each team."""
        teams = set(data['home_team'].unique()) | set(data['away_team'].unique())
        
        for team in teams:
            home_matches = data[data['home_team'] == team]
            away_matches = data[data['away_team'] == team]
            
            # Goals
            home_goals_scored = home_matches['home_goals'].sum()
            home_goals_conceded = home_matches['away_goals'].sum()
            away_goals_scored = away_matches['away_goals'].sum()
            away_goals_conceded = away_matches['home_goals'].sum()
            
            total_matches = len(home_matches) + len(away_matches)
            total_goals_scored = home_goals_scored + away_goals_scored
            total_goals_conceded = home_goals_conceded + away_goals_conceded
            
            # Results
            home_wins = (home_matches['result'] == 'H').sum()
            away_wins = (away_matches['result'] == 'A').sum()
            home_draws = (home_matches['result'] == 'D').sum()
            away_draws = (away_matches['result'] == 'D').sum()
            home_losses = (home_matches['result'] == 'A').sum()
            away_losses = (away_matches['result'] == 'H').sum()
            
            total_wins = home_wins + away_wins
            total_draws = home_draws + away_draws
            total_losses = home_losses + away_losses
            
            # Points
            total_points = total_wins * 3 + total_draws
            
            self.team_stats[team] = {
                # Basic stats
                'total_matches': total_matches,
                'total_wins': total_wins,
                'total_draws': total_draws,
                'total_losses': total_losses,
                'total_points': total_points,
                
                # Goals
                'goals_scored': total_goals_scored,
                'goals_conceded': total_goals_conceded,
                'goal_difference': total_goals_scored - total_goals_conceded,
                
                # Rates (per match)
                'win_rate': total_wins / max(total_matches, 1),
                'draw_rate': total_draws / max(total_matches, 1),
                'loss_rate': total_losses / max(total_matches, 1),
                'goals_scored_per_match': total_goals_scored / max(total_matches, 1),
                'goals_conceded_per_match': total_goals_conceded / max(total_matches, 1),
                'points_per_match': total_points / max(total_matches, 1),
                
                # Home specific
                'home_matches': len(home_matches),
                'home_wins': home_wins,
                'home_win_rate': home_wins / max(len(home_matches), 1),
                'home_goals_scored': home_goals_scored,
                'home_goals_conceded': home_goals_conceded,
                'home_goals_per_match': home_goals_scored / max(len(home_matches), 1),
                
                # Away specific
                'away_matches': len(away_matches),
                'away_wins': away_wins,
                'away_win_rate': away_wins / max(len(away_matches), 1),
                'away_goals_scored': away_goals_scored,
                'away_goals_conceded': away_goals_conceded,
                'away_goals_per_match': away_goals_scored / max(len(away_matches), 1),
            }
    
    def _get_recent_form(self, data, team, before_date, n_matches=None):
        """Get recent form metrics for a team."""
        if n_matches is None:
            n_matches = self.n_recent_matches
            
        # Get all matches for the team before the date
        home_matches = data[(data['home_team'] == team) & (data['date'] < before_date)].copy()
        away_matches = data[(data['away_team'] == team) & (data['date'] < before_date)].copy()
        
        # Add result points
        home_matches['points'] = home_matches['result'].map({'H': 3, 'D': 1, 'A': 0})
        home_matches['goals_for'] = home_matches['home_goals']
        home_matches['goals_against'] = home_matches['away_goals']
        
        away_matches['points'] = away_matches['result'].map({'A': 3, 'D': 1, 'H': 0})
        away_matches['goals_for'] = away_matches['away_goals']
        away_matches['goals_against'] = away_matches['home_goals']
        
        # Combine and sort
        all_matches = pd.concat([
            home_matches[['date', 'points', 'goals_for', 'goals_against']],
            away_matches[['date', 'points', 'goals_for', 'goals_against']]
        ]).sort_values('date', ascending=False)
        
        if len(all_matches) == 0:
            return {
                'form_points': 1.5,
                'form_goals_scored': 1.5,
                'form_goals_conceded': 1.5,
                'form_goal_diff': 0,
                'form_win_rate': 0.33,
            }
        
        recent = all_matches.head(n_matches)
        
        return {
            'form_points': recent['points'].mean(),
            'form_goals_scored': recent['goals_for'].mean(),
            'form_goals_conceded': recent['goals_against'].mean(),
            'form_goal_diff': (recent['goals_for'] - recent['goals_against']).mean(),
            'form_win_rate': (recent['points'] == 3).mean(),
        }
    
    def _get_head_to_head(self, data, home_team, away_team, before_date, n_matches=5):
        """Get head-to-head record between two teams."""
        h2h = data[
            ((data['home_team'] == home_team) & (data['away_team'] == away_team) |
             (data['home_team'] == away_team) & (data['away_team'] == home_team)) &
            (data['date'] < before_date)
        ].sort_values('date', ascending=False).head(n_matches)
        
        if len(h2h) == 0:
            return {
                'h2h_home_wins': 0.33,
                'h2h_draws': 0.33,
                'h2h_away_wins': 0.33,
            }
        
        # Count results from home_team perspective
        home_wins = 0
        away_wins = 0
        draws = 0
        
        for _, match in h2h.iterrows():
            if match['result'] == 'D':
                draws += 1
            elif match['home_team'] == home_team:
                if match['result'] == 'H':
                    home_wins += 1
                else:
                    away_wins += 1
            else:  # home_team was away in this match
                if match['result'] == 'A':
                    home_wins += 1
                else:
                    away_wins += 1
        
        total = len(h2h)
        return {
            'h2h_home_wins': home_wins / total,
            'h2h_draws': draws / total,
            'h2h_away_wins': away_wins / total,
        }
    
    def _extract_features(self, data, train_data=None):
        """Extract comprehensive features for each match."""
        features = []
        hist_data = train_data if train_data is not None else data
        
        for _, match in data.iterrows():
            home_team = match['home_team']
            away_team = match['away_team']
            match_date = match['date']
            
            # Get team stats
            home_stats = self.team_stats.get(home_team, {})
            away_stats = self.team_stats.get(away_team, {})
            
            # Get recent form
            home_form = self._get_recent_form(hist_data, home_team, match_date)
            away_form = self._get_recent_form(hist_data, away_team, match_date)
            
            # Get head-to-head
            h2h = self._get_head_to_head(hist_data, home_team, away_team, match_date)
            
            # Build feature vector
            feature_vector = [
                # Team strength (historical)
                home_stats.get('points_per_match', 1.5),
                away_stats.get('points_per_match', 1.5),
                home_stats.get('points_per_match', 1.5) - away_stats.get('points_per_match', 1.5),
                
                # Win rates
                home_stats.get('win_rate', 0.33),
                away_stats.get('win_rate', 0.33),
                home_stats.get('home_win_rate', 0.45),
                away_stats.get('away_win_rate', 0.30),
                
                # Goal scoring
                home_stats.get('goals_scored_per_match', 1.5),
                away_stats.get('goals_scored_per_match', 1.5),
                home_stats.get('goals_conceded_per_match', 1.5),
                away_stats.get('goals_conceded_per_match', 1.5),
                
                # Goal differences
                home_stats.get('goal_difference', 0) / max(home_stats.get('total_matches', 1), 1),
                away_stats.get('goal_difference', 0) / max(away_stats.get('total_matches', 1), 1),
                
                # Home/away specific scoring
                home_stats.get('home_goals_per_match', 1.5),
                away_stats.get('away_goals_per_match', 1.0),
                
                # Recent form
                home_form['form_points'],
                away_form['form_points'],
                home_form['form_points'] - away_form['form_points'],
                home_form['form_goals_scored'],
                away_form['form_goals_scored'],
                home_form['form_goals_conceded'],
                away_form['form_goals_conceded'],
                home_form['form_goal_diff'],
                away_form['form_goal_diff'],
                home_form['form_win_rate'],
                away_form['form_win_rate'],
                
                # Head-to-head
                h2h['h2h_home_wins'],
                h2h['h2h_draws'],
                h2h['h2h_away_wins'],
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def fit(self, train_data):
        """Fit the Random Forest model."""
        print("Fitting Random Forest Model...")
        
        train_data = train_data.copy()
        train_data['date'] = pd.to_datetime(train_data['date'])
        
        # Calculate team statistics
        self._calculate_team_stats(train_data)
        print(f"  Teams: {len(self.team_stats)}")
        print(f"  Matches: {len(train_data)}")
        
        # Extract features
        X = self._extract_features(train_data)
        y = train_data['result'].values
        
        # Define feature names
        self.feature_names = [
            'Home PPM', 'Away PPM', 'PPM Difference',
            'Home Win Rate', 'Away Win Rate', 'Home Home Win Rate', 'Away Away Win Rate',
            'Home Goals/Match', 'Away Goals/Match', 'Home Conceded/Match', 'Away Conceded/Match',
            'Home GD/Match', 'Away GD/Match',
            'Home Goals at Home', 'Away Goals Away',
            'Home Form Points', 'Away Form Points', 'Form Points Diff',
            'Home Form Goals', 'Away Form Goals', 'Home Form Conceded', 'Away Form Conceded',
            'Home Form GD', 'Away Form GD', 'Home Form Win%', 'Away Form Win%',
            'H2H Home Wins', 'H2H Draws', 'H2H Away Wins',
        ]
        
        print(f"  Features: {len(self.feature_names)}")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Fit model
        self.model.fit(X_scaled, y_encoded)
        
        # Store training data
        self.train_data = train_data
        
        print(f"  Trees: {self.n_estimators}")
        print(f"  Max Depth: {self.max_depth}")
        print(f"  Classes: {self.label_encoder.classes_}")
        
        return self
    
    def predict_proba(self, test_data):
        """Predict match outcome probabilities."""
        test_data = test_data.copy()
        test_data['date'] = pd.to_datetime(test_data['date'])
        
        X = self._extract_features(test_data, self.train_data)
        X_scaled = self.scaler.transform(X)
        
        probs = self.model.predict_proba(X_scaled)
        
        # Reorder to [H, D, A] format
        class_order = {c: i for i, c in enumerate(self.label_encoder.classes_)}
        reordered = np.zeros_like(probs)
        reordered[:, 0] = probs[:, class_order.get('H', 0)]
        reordered[:, 1] = probs[:, class_order.get('D', 1)]
        reordered[:, 2] = probs[:, class_order.get('A', 2)]
        
        return reordered
    
    def predict(self, test_data):
        """Predict match outcomes (H/D/A)."""
        probs = self.predict_proba(test_data)
        class_map = {0: 'H', 1: 'D', 2: 'A'}
        predictions = [class_map[idx] for idx in np.argmax(probs, axis=1)]
        return np.array(predictions)
    
    def get_feature_importance(self):
        """Get feature importance from the Random Forest."""
        importance = self.model.feature_importances_
        
        return pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)


# =============================================================================
# XGBoost Model
# =============================================================================

class XGBoostModel:
    """
    XGBoost Classifier for football match prediction.
    
    Uses gradient boosting with regularization for better generalization.
    Features same comprehensive feature engineering as Random Forest.
    """
    
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1, 
                 n_recent_matches=10, random_state=42):
        """
        Initialize XGBoost model.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum depth of each tree
            learning_rate: Boosting learning rate (eta)
            n_recent_matches: Number of recent matches for form calculation
            random_state: Random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_recent_matches = n_recent_matches
        self.random_state = random_state
        
        if XGBOOST_AVAILABLE:
            self.model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                objective='multi:softprob',
                num_class=3,
                eval_metric='mlogloss',
                use_label_encoder=False,
                random_state=random_state,
                n_jobs=-1,
                verbosity=0
            )
        else:
            self.model = None
            
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.team_stats = {}
        self.feature_names = []
        
    def _calculate_team_stats(self, data):
        """Calculate comprehensive statistics for each team."""
        teams = set(data['home_team'].unique()) | set(data['away_team'].unique())
        
        for team in teams:
            home_matches = data[data['home_team'] == team]
            away_matches = data[data['away_team'] == team]
            
            home_goals_scored = home_matches['home_goals'].sum()
            home_goals_conceded = home_matches['away_goals'].sum()
            away_goals_scored = away_matches['away_goals'].sum()
            away_goals_conceded = away_matches['home_goals'].sum()
            
            total_matches = len(home_matches) + len(away_matches)
            total_goals_scored = home_goals_scored + away_goals_scored
            total_goals_conceded = home_goals_conceded + away_goals_conceded
            
            home_wins = (home_matches['result'] == 'H').sum()
            away_wins = (away_matches['result'] == 'A').sum()
            home_draws = (home_matches['result'] == 'D').sum()
            away_draws = (away_matches['result'] == 'D').sum()
            
            total_wins = home_wins + away_wins
            total_draws = home_draws + away_draws
            total_points = total_wins * 3 + total_draws
            
            self.team_stats[team] = {
                'total_matches': total_matches,
                'total_points': total_points,
                'goals_scored': total_goals_scored,
                'goals_conceded': total_goals_conceded,
                'goal_difference': total_goals_scored - total_goals_conceded,
                'win_rate': total_wins / max(total_matches, 1),
                'draw_rate': total_draws / max(total_matches, 1),
                'goals_scored_per_match': total_goals_scored / max(total_matches, 1),
                'goals_conceded_per_match': total_goals_conceded / max(total_matches, 1),
                'points_per_match': total_points / max(total_matches, 1),
                'home_win_rate': home_wins / max(len(home_matches), 1),
                'away_win_rate': away_wins / max(len(away_matches), 1),
                'home_goals_per_match': home_goals_scored / max(len(home_matches), 1),
                'away_goals_per_match': away_goals_scored / max(len(away_matches), 1),
            }
    
    def _get_recent_form(self, data, team, before_date, n_matches=None):
        """Get recent form metrics for a team."""
        if n_matches is None:
            n_matches = self.n_recent_matches
            
        home_matches = data[(data['home_team'] == team) & (data['date'] < before_date)].copy()
        away_matches = data[(data['away_team'] == team) & (data['date'] < before_date)].copy()
        
        home_matches['points'] = home_matches['result'].map({'H': 3, 'D': 1, 'A': 0})
        home_matches['goals_for'] = home_matches['home_goals']
        home_matches['goals_against'] = home_matches['away_goals']
        
        away_matches['points'] = away_matches['result'].map({'A': 3, 'D': 1, 'H': 0})
        away_matches['goals_for'] = away_matches['away_goals']
        away_matches['goals_against'] = away_matches['home_goals']
        
        all_matches = pd.concat([
            home_matches[['date', 'points', 'goals_for', 'goals_against']],
            away_matches[['date', 'points', 'goals_for', 'goals_against']]
        ]).sort_values('date', ascending=False)
        
        if len(all_matches) == 0:
            return {'form_points': 1.5, 'form_goals_scored': 1.5, 
                    'form_goals_conceded': 1.5, 'form_goal_diff': 0, 'form_win_rate': 0.33}
        
        recent = all_matches.head(n_matches)
        return {
            'form_points': recent['points'].mean(),
            'form_goals_scored': recent['goals_for'].mean(),
            'form_goals_conceded': recent['goals_against'].mean(),
            'form_goal_diff': (recent['goals_for'] - recent['goals_against']).mean(),
            'form_win_rate': (recent['points'] == 3).mean(),
        }
    
    def _get_head_to_head(self, data, home_team, away_team, before_date, n_matches=5):
        """Get head-to-head record between two teams."""
        h2h = data[
            ((data['home_team'] == home_team) & (data['away_team'] == away_team) |
             (data['home_team'] == away_team) & (data['away_team'] == home_team)) &
            (data['date'] < before_date)
        ].sort_values('date', ascending=False).head(n_matches)
        
        if len(h2h) == 0:
            return {'h2h_home_wins': 0.33, 'h2h_draws': 0.33, 'h2h_away_wins': 0.33}
        
        home_wins = 0
        away_wins = 0
        draws = 0
        
        for _, match in h2h.iterrows():
            if match['result'] == 'D':
                draws += 1
            elif match['home_team'] == home_team:
                if match['result'] == 'H':
                    home_wins += 1
                else:
                    away_wins += 1
            else:
                if match['result'] == 'A':
                    home_wins += 1
                else:
                    away_wins += 1
        
        total = len(h2h)
        return {'h2h_home_wins': home_wins / total, 'h2h_draws': draws / total, 
                'h2h_away_wins': away_wins / total}
    
    def _extract_features(self, data, train_data=None):
        """Extract comprehensive features for each match."""
        features = []
        hist_data = train_data if train_data is not None else data
        
        for _, match in data.iterrows():
            home_team = match['home_team']
            away_team = match['away_team']
            match_date = match['date']
            
            home_stats = self.team_stats.get(home_team, {})
            away_stats = self.team_stats.get(away_team, {})
            home_form = self._get_recent_form(hist_data, home_team, match_date)
            away_form = self._get_recent_form(hist_data, away_team, match_date)
            h2h = self._get_head_to_head(hist_data, home_team, away_team, match_date)
            
            feature_vector = [
                home_stats.get('points_per_match', 1.5),
                away_stats.get('points_per_match', 1.5),
                home_stats.get('points_per_match', 1.5) - away_stats.get('points_per_match', 1.5),
                home_stats.get('win_rate', 0.33),
                away_stats.get('win_rate', 0.33),
                home_stats.get('home_win_rate', 0.45),
                away_stats.get('away_win_rate', 0.30),
                home_stats.get('goals_scored_per_match', 1.5),
                away_stats.get('goals_scored_per_match', 1.5),
                home_stats.get('goals_conceded_per_match', 1.5),
                away_stats.get('goals_conceded_per_match', 1.5),
                home_stats.get('goal_difference', 0) / max(home_stats.get('total_matches', 1), 1),
                away_stats.get('goal_difference', 0) / max(away_stats.get('total_matches', 1), 1),
                home_stats.get('home_goals_per_match', 1.5),
                away_stats.get('away_goals_per_match', 1.0),
                home_form['form_points'],
                away_form['form_points'],
                home_form['form_points'] - away_form['form_points'],
                home_form['form_goals_scored'],
                away_form['form_goals_scored'],
                home_form['form_goals_conceded'],
                away_form['form_goals_conceded'],
                home_form['form_goal_diff'],
                away_form['form_goal_diff'],
                home_form['form_win_rate'],
                away_form['form_win_rate'],
                h2h['h2h_home_wins'],
                h2h['h2h_draws'],
                h2h['h2h_away_wins'],
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def fit(self, train_data):
        """Fit the XGBoost model."""
        if not XGBOOST_AVAILABLE:
            print("XGBoost not available. Please install with 'pip install xgboost'")
            return self
            
        print("Fitting XGBoost Model...")
        
        train_data = train_data.copy()
        train_data['date'] = pd.to_datetime(train_data['date'])
        
        self._calculate_team_stats(train_data)
        print(f"  Teams: {len(self.team_stats)}")
        print(f"  Matches: {len(train_data)}")
        
        X = self._extract_features(train_data)
        y = train_data['result'].values
        
        self.feature_names = [
            'Home PPM', 'Away PPM', 'PPM Difference',
            'Home Win Rate', 'Away Win Rate', 'Home Home Win Rate', 'Away Away Win Rate',
            'Home Goals/Match', 'Away Goals/Match', 'Home Conceded/Match', 'Away Conceded/Match',
            'Home GD/Match', 'Away GD/Match',
            'Home Goals at Home', 'Away Goals Away',
            'Home Form Points', 'Away Form Points', 'Form Points Diff',
            'Home Form Goals', 'Away Form Goals', 'Home Form Conceded', 'Away Form Conceded',
            'Home Form GD', 'Away Form GD', 'Home Form Win%', 'Away Form Win%',
            'H2H Home Wins', 'H2H Draws', 'H2H Away Wins',
        ]
        
        print(f"  Features: {len(self.feature_names)}")
        
        X_scaled = self.scaler.fit_transform(X)
        y_encoded = self.label_encoder.fit_transform(y)
        
        self.model.fit(X_scaled, y_encoded)
        self.train_data = train_data
        
        print(f"  Boosting Rounds: {self.n_estimators}")
        print(f"  Max Depth: {self.max_depth}")
        print(f"  Learning Rate: {self.learning_rate}")
        print(f"  Classes: {self.label_encoder.classes_}")
        
        return self
    
    def predict_proba(self, test_data):
        """Predict match outcome probabilities."""
        if not XGBOOST_AVAILABLE:
            return np.full((len(test_data), 3), 1/3)
            
        test_data = test_data.copy()
        test_data['date'] = pd.to_datetime(test_data['date'])
        
        X = self._extract_features(test_data, self.train_data)
        X_scaled = self.scaler.transform(X)
        
        probs = self.model.predict_proba(X_scaled)
        
        class_order = {c: i for i, c in enumerate(self.label_encoder.classes_)}
        reordered = np.zeros_like(probs)
        reordered[:, 0] = probs[:, class_order.get('H', 0)]
        reordered[:, 1] = probs[:, class_order.get('D', 1)]
        reordered[:, 2] = probs[:, class_order.get('A', 2)]
        
        return reordered
    
    def predict(self, test_data):
        """Predict match outcomes (H/D/A)."""
        probs = self.predict_proba(test_data)
        class_map = {0: 'H', 1: 'D', 2: 'A'}
        predictions = [class_map[idx] for idx in np.argmax(probs, axis=1)]
        return np.array(predictions)
    
    def get_feature_importance(self):
        """Get feature importance from XGBoost."""
        if not XGBOOST_AVAILABLE or self.model is None:
            return pd.DataFrame({'Feature': [], 'Importance': []})
            
        importance = self.model.feature_importances_
        
        return pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)


# =============================================================================
# Evaluation Functions
# =============================================================================

def evaluate_model(name, y_test, y_pred, probs=None):
    """Evaluate a model and print results."""
    accuracy = accuracy_score(y_test, y_pred)
    
    print("=" * 60)
    print(f"MODEL: {name.upper()}")
    print("=" * 60)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Away', 'Draw', 'Home'], zero_division=0))
    
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred, labels=['A', 'D', 'H'])
    print(cm)
    
    return accuracy


def plot_feature_importance(model, top_n=15):
    """Plot feature importance."""
    importance = model.get_feature_importance()
    top_features = importance.head(top_n)
    
    plt.figure(figsize=(10, 8))
    plt.barh(top_features['Feature'], top_features['Importance'], color='#4ECDC4')
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importances (Random Forest)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('data/rf_feature_importance.png', dpi=150)
    print(f"\nPlot saved to 'data/rf_feature_importance.png'")
    plt.show()


# =============================================================================
# Main Execution
# =============================================================================

def main():
    """Run machine learning models and evaluate performance."""
    print("=" * 70)
    print("FOOTBALL MATCH PREDICTION - MACHINE LEARNING MODELS")
    print("=" * 70)
    
    # 1. Load and prepare data
    print("\n1. LOADING DATA")
    print("-" * 40)
    data = load_and_prepare_data()
    if data is None:
        print("Error loading data. Run update_data.py first.")
        return
    print(f"Total completed matches: {len(data)}")
    
    # 2. Create train/test split
    print("\n2. CREATING TRAIN/TEST SPLIT")
    print("-" * 40)
    train_data, test_data = create_temporal_split(data)
    
    print(f"Training set: {len(train_data)} matches")
    print(f"  Date range: {train_data['date'].min().date()} to {train_data['date'].max().date()}")
    print(f"\nTest set: {len(test_data)} matches")
    print(f"  Date range: {test_data['date'].min().date()} to {test_data['date'].max().date()}")
    
    y_test = test_data['result'].values
    
    # 3. Train Random Forest Model
    print("\n3. TRAINING RANDOM FOREST MODEL")
    print("-" * 40)
    
    rf_model = RandomForestModel(n_estimators=100, max_depth=10, n_recent_matches=10)
    rf_model.fit(train_data)
    
    # Make predictions
    rf_pred = rf_model.predict(test_data)
    rf_probs = rf_model.predict_proba(test_data)
    
    # Show sample predictions
    print("\nSample predictions (first 5 matches):")
    for i, (_, match) in enumerate(test_data.head().iterrows()):
        print(f"  {match['home_team']} vs {match['away_team']}:")
        print(f"    Probabilities: H={rf_probs[i][0]:.1%}, D={rf_probs[i][1]:.1%}, A={rf_probs[i][2]:.1%}")
        print(f"    Prediction: {rf_pred[i]}, Actual: {match['result']}")
    
    # 4. Train XGBoost Model
    print("\n4. TRAINING XGBOOST MODEL")
    print("-" * 40)
    
    xgb_model = None
    xgb_accuracy = 0.0
    
    if XGBOOST_AVAILABLE:
        xgb_model = XGBoostModel(n_estimators=100, max_depth=6, learning_rate=0.1, n_recent_matches=10)
        xgb_model.fit(train_data)
        
        # Make predictions
        xgb_pred = xgb_model.predict(test_data)
        xgb_probs = xgb_model.predict_proba(test_data)
        
        # Show sample predictions
        print("\nSample predictions (first 5 matches):")
        for i, (_, match) in enumerate(test_data.head().iterrows()):
            print(f"  {match['home_team']} vs {match['away_team']}:")
            print(f"    Probabilities: H={xgb_probs[i][0]:.1%}, D={xgb_probs[i][1]:.1%}, A={xgb_probs[i][2]:.1%}")
            print(f"    Prediction: {xgb_pred[i]}, Actual: {match['result']}")
    else:
        print("XGBoost not available. Install with: pip install xgboost")
    
    # 5. Evaluate models
    print("\n5. MODEL EVALUATION")
    print("-" * 40)
    
    rf_accuracy = evaluate_model("Random Forest", y_test, rf_pred, rf_probs)
    
    if XGBOOST_AVAILABLE:
        xgb_accuracy = evaluate_model("XGBoost", y_test, xgb_pred, xgb_probs)
    
    # 6. Feature Importance
    print("\n6. FEATURE IMPORTANCE")
    print("-" * 40)
    
    print("\n--- Random Forest ---")
    rf_importance = rf_model.get_feature_importance()
    print(rf_importance.head(10).to_string(index=False))
    
    if XGBOOST_AVAILABLE and xgb_model:
        print("\n--- XGBoost ---")
        xgb_importance = xgb_model.get_feature_importance()
        print(xgb_importance.head(10).to_string(index=False))
    
    # 7. Compare with baselines and statistical models
    print("\n7. COMPARISON WITH OTHER MODELS")
    print("-" * 40)
    
    try:
        with open('data/baseline_results.json', 'r') as f:
            baseline_results = json.load(f)
        best_baseline = baseline_results['always_home_baseline']['accuracy']
    except FileNotFoundError:
        best_baseline = 0.4449
    
    try:
        with open('data/statistical_model_results.json', 'r') as f:
            stat_results = json.load(f)
        poisson_acc = stat_results['poisson_regression']['accuracy']
        logistic_acc = stat_results['logistic_regression']['accuracy']
        elo_acc = stat_results['elo_rating']['accuracy']
    except FileNotFoundError:
        poisson_acc = 0.5074
        logistic_acc = 0.4890
        elo_acc = 0.5037
    
    print(f"\n{'Model':<25} {'Accuracy':>10} {'vs Baseline':>15}")
    print("-" * 50)
    print(f"{'Always Home (Baseline)':<25} {best_baseline:>10.2%} {'-':>15}")
    print(f"{'Poisson Regression':<25} {poisson_acc:>10.2%} {poisson_acc - best_baseline:>+15.2%}")
    print(f"{'Logistic Regression':<25} {logistic_acc:>10.2%} {logistic_acc - best_baseline:>+15.2%}")
    print(f"{'Elo Rating':<25} {elo_acc:>10.2%} {elo_acc - best_baseline:>+15.2%}")
    print(f"{'Random Forest':<25} {rf_accuracy:>10.2%} {rf_accuracy - best_baseline:>+15.2%}")
    if XGBOOST_AVAILABLE:
        print(f"{'XGBoost':<25} {xgb_accuracy:>10.2%} {xgb_accuracy - best_baseline:>+15.2%}")
    
    all_accuracies = {
        'Poisson': poisson_acc,
        'Logistic': logistic_acc,
        'Elo': elo_acc,
        'Random Forest': rf_accuracy
    }
    if XGBOOST_AVAILABLE:
        all_accuracies['XGBoost'] = xgb_accuracy
        
    best_model = max(all_accuracies, key=all_accuracies.get)
    best_accuracy = all_accuracies[best_model]
    
    print(f"\n🏆 Best Model: {best_model} with {best_accuracy:.2%} accuracy")
    
    ml_best = max(rf_accuracy, xgb_accuracy) if XGBOOST_AVAILABLE else rf_accuracy
    if ml_best >= best_accuracy:
        print("✅ ML model is the best or tied for best!")
    elif ml_best > best_baseline:
        print("✅ ML models BEAT the baseline!")
    else:
        print("❌ ML models do not beat the baseline.")
    
    # 8. Save results
    print("\n8. SAVING RESULTS")
    print("-" * 40)
    
    ml_results = {
        'random_forest': {
            'accuracy': rf_accuracy,
            'n_estimators': rf_model.n_estimators,
            'max_depth': rf_model.max_depth,
            'n_features': len(rf_model.feature_names),
            'n_recent_matches': rf_model.n_recent_matches
        },
        'test_set_info': {
            'n_samples': len(y_test),
            'date_range': f"{test_data['date'].min().date()} to {test_data['date'].max().date()}"
        }
    }
    
    if XGBOOST_AVAILABLE and xgb_model:
        ml_results['xgboost'] = {
            'accuracy': xgb_accuracy,
            'n_estimators': xgb_model.n_estimators,
            'max_depth': xgb_model.max_depth,
            'learning_rate': xgb_model.learning_rate,
            'n_features': len(xgb_model.feature_names),
            'n_recent_matches': xgb_model.n_recent_matches
        }
    
    with open('data/ml_model_results.json', 'w') as f:
        json.dump(ml_results, f, indent=2)
    
    print("Results saved to 'data/ml_model_results.json'")
    
    # 9. Generate visualizations
    print("\n9. GENERATING VISUALIZATIONS")
    print("-" * 40)
    
    plot_feature_importance(rf_model)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    xgb_summary = ""
    if XGBOOST_AVAILABLE:
        xgb_summary = f"""
XGBOOST:
• Accuracy: {xgb_accuracy:.2%}
• Boosting Rounds: {xgb_model.n_estimators}
• Max Depth: {xgb_model.max_depth}
• Learning Rate: {xgb_model.learning_rate}
• vs Baseline: {xgb_accuracy - best_baseline:+.2%}
"""
    
    print(f"""
Machine Learning Models Results:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RANDOM FOREST:
• Accuracy: {rf_accuracy:.2%}
• Trees: {rf_model.n_estimators}
• Max Depth: {rf_model.max_depth}
• Features: {len(rf_model.feature_names)}
• vs Baseline: {rf_accuracy - best_baseline:+.2%}
{xgb_summary}
TOP FEATURES (Random Forest):
{rf_importance.head(5).to_string(index=False)}

NEXT STEPS:
1. Hyperparameter tuning (GridSearchCV)
2. Implement ensemble of all models
3. Add betting odds as features
    """)
    
    if XGBOOST_AVAILABLE:
        return {'random_forest': rf_model, 'xgboost': xgb_model}, {'random_forest': rf_accuracy, 'xgboost': xgb_accuracy}
    return {'random_forest': rf_model}, {'random_forest': rf_accuracy}


if __name__ == "__main__":
    models, accuracies = main()
