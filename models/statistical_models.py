"""
Statistical Models for Football Match Prediction
=================================================

This module implements statistical models for predicting football match outcomes.

Models Implemented:
1. Poisson Regression - Models goal scoring using Poisson distribution
   Based on the Dixon-Coles approach with team attack/defense ratings
2. Logistic Regression - Standard ML approach with engineered features

The Poisson model estimates:
- Team attack strength (ability to score)
- Team defense strength (ability to prevent goals)
- Home advantage factor
"""

import pandas as pd
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import json
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# Helper Functions
# =============================================================================

def extract_goals(score):
    """Extract home and away goals from score string.
    
    Args:
        score: Score string in format 'X–Y' or 'X-Y'
        
    Returns:
        tuple: (home_goals, away_goals) or (None, None) if invalid
    """
    if pd.isna(score):
        return None, None
    try:
        score = str(score).replace('–', '-')
        home_goals, away_goals = map(int, score.split('-'))
        return home_goals, away_goals
    except:
        return None, None


def extract_result(score):
    """Extract match result from score string."""
    home_goals, away_goals = extract_goals(score)
    if home_goals is None:
        return None
    if home_goals > away_goals:
        return 'H'
    elif home_goals < away_goals:
        return 'A'
    else:
        return 'D'


def load_and_prepare_data(data_dir='data', use_updated=True):
    """Load schedule data for all available seasons.
    
    Args:
        data_dir: Directory containing data files
        use_updated: If True, use new MatchHistory format (epl_all_schedule.csv)
                    If False, use old FBref format (epl_20XX_schedule.csv)
    """
    if use_updated:
        # Use updated MatchHistory data (more matches, includes betting odds)
        try:
            all_schedules = pd.read_csv(f'{data_dir}/epl_all_schedule.csv')
            
            # MatchHistory format: FTHG/FTAG for goals, FTR for result
            all_schedules['home_goals'] = all_schedules['FTHG']
            all_schedules['away_goals'] = all_schedules['FTAG']
            all_schedules['result'] = all_schedules['FTR']  # Already H/D/A format
            
            # Ensure consistent team name format
            all_schedules['home_team'] = all_schedules['home_team'].str.strip()
            all_schedules['away_team'] = all_schedules['away_team'].str.strip()
            
            print(f"Loaded {len(all_schedules)} matches from MatchHistory data")
            return all_schedules
        except FileNotFoundError:
            print("Updated data not found, falling back to FBref format...")
            use_updated = False
    
    if not use_updated:
        # Original FBref format
        schedule_2023 = pd.read_csv(f'{data_dir}/epl_2023_schedule.csv')
        schedule_2024 = pd.read_csv(f'{data_dir}/epl_2024_schedule.csv')
        schedule_2025 = pd.read_csv(f'{data_dir}/epl_2025_schedule.csv')
        
        all_schedules = pd.concat([schedule_2023, schedule_2024, schedule_2025], ignore_index=True)
        
        # Extract goals and results from score string
        goals = all_schedules['score'].apply(extract_goals)
        all_schedules['home_goals'] = goals.apply(lambda x: x[0])
        all_schedules['away_goals'] = goals.apply(lambda x: x[1])
        all_schedules['result'] = all_schedules['score'].apply(extract_result)
        
        # Filter to completed matches
        completed = all_schedules[all_schedules['result'].notna()].copy()
        
        return completed


def create_temporal_split(data, test_ratio=0.2):
    """Create train/test split using temporal ordering."""
    data['date'] = pd.to_datetime(data['date'])
    data = data.sort_values('date').reset_index(drop=True)
    
    split_idx = int(len(data) * (1 - test_ratio))
    train_data = data.iloc[:split_idx].copy()
    test_data = data.iloc[split_idx:].copy()
    
    return train_data, test_data


# =============================================================================
# Poisson Regression Model
# =============================================================================

class PoissonRegressionModel:
    """
    Poisson Regression Model for Football Match Prediction
    
    This model estimates team-specific attack and defense strengths,
    along with a home advantage factor. Goals are modeled as:
    
    Home goals ~ Poisson(home_attack * away_defense * home_advantage * league_avg)
    Away goals ~ Poisson(away_attack * home_defense * league_avg)
    
    Based on the methodology from:
    - Maher (1982): "Modelling association football scores"
    - Dixon & Coles (1997): "Modelling Association Football Scores and Inefficiencies in the Football Betting Market"
    """
    
    def __init__(self, regularization=0.001):
        self.regularization = regularization
        self.teams = None
        self.attack_ratings = None
        self.defense_ratings = None
        self.home_advantage = None
        self.league_avg_goals = None
        self.n_teams = None
        
    def fit(self, train_data):
        """
        Fit the Poisson model to training data.
        
        Args:
            train_data: DataFrame with columns: home_team, away_team, home_goals, away_goals
        """
        print("Fitting Poisson Regression Model...")
        
        # Get unique teams
        home_teams = set(train_data['home_team'].unique())
        away_teams = set(train_data['away_team'].unique())
        self.teams = sorted(home_teams.union(away_teams))
        self.n_teams = len(self.teams)
        self.team_to_idx = {team: idx for idx, team in enumerate(self.teams)}
        
        # Calculate league average goals
        self.league_avg_goals = train_data['home_goals'].mean()
        
        print(f"  Teams: {self.n_teams}")
        print(f"  Matches: {len(train_data)}")
        print(f"  League avg goals: {self.league_avg_goals:.3f}")
        
        # Initialize parameters
        # Parameters: [attack_1, ..., attack_n, defense_1, ..., defense_n, home_adv]
        n_params = 2 * self.n_teams + 1
        initial_params = np.ones(n_params)
        initial_params[-1] = 1.2  # Initial home advantage
        
        # Optimize using maximum likelihood
        result = minimize(
            self._negative_log_likelihood,
            initial_params,
            args=(train_data,),
            method='L-BFGS-B',
            options={'maxiter': 1000}
        )
        
        # Extract fitted parameters
        params = result.x
        self.attack_ratings = dict(zip(self.teams, params[:self.n_teams]))
        self.defense_ratings = dict(zip(self.teams, params[self.n_teams:2*self.n_teams]))
        self.home_advantage = params[-1]
        
        # Normalize ratings (geometric mean = 1)
        attack_mean = np.exp(np.mean(np.log(list(self.attack_ratings.values()))))
        defense_mean = np.exp(np.mean(np.log(list(self.defense_ratings.values()))))
        
        self.attack_ratings = {t: r/attack_mean for t, r in self.attack_ratings.items()}
        self.defense_ratings = {t: r/defense_mean for t, r in self.defense_ratings.items()}
        
        print(f"  Home advantage: {self.home_advantage:.3f}")
        print(f"  Optimization converged: {result.success}")
        
        return self
    
    def _negative_log_likelihood(self, params, data):
        """Calculate negative log-likelihood for optimization."""
        attack = params[:self.n_teams]
        defense = params[self.n_teams:2*self.n_teams]
        home_adv = params[-1]
        
        log_likelihood = 0
        
        for _, match in data.iterrows():
            home_idx = self.team_to_idx.get(match['home_team'])
            away_idx = self.team_to_idx.get(match['away_team'])
            
            if home_idx is None or away_idx is None:
                continue
            
            # Expected goals
            home_exp = attack[home_idx] * defense[away_idx] * home_adv * self.league_avg_goals
            away_exp = attack[away_idx] * defense[home_idx] * self.league_avg_goals
            
            # Ensure positive values
            home_exp = max(home_exp, 0.01)
            away_exp = max(away_exp, 0.01)
            
            # Log-likelihood contribution
            home_goals = match['home_goals']
            away_goals = match['away_goals']
            
            log_likelihood += poisson.logpmf(home_goals, home_exp)
            log_likelihood += poisson.logpmf(away_goals, away_exp)
        
        # Add regularization to prevent extreme values
        reg_term = self.regularization * (np.sum((attack - 1)**2) + np.sum((defense - 1)**2))
        
        return -log_likelihood + reg_term
    
    def predict_expected_goals(self, home_team, away_team):
        """
        Predict expected goals for a match.
        
        Args:
            home_team: Name of home team
            away_team: Name of away team
            
        Returns:
            tuple: (home_expected_goals, away_expected_goals)
        """
        # Get team ratings (use average if team not seen)
        home_attack = self.attack_ratings.get(home_team, 1.0)
        home_defense = self.defense_ratings.get(home_team, 1.0)
        away_attack = self.attack_ratings.get(away_team, 1.0)
        away_defense = self.defense_ratings.get(away_team, 1.0)
        
        home_exp = home_attack * away_defense * self.home_advantage * self.league_avg_goals
        away_exp = away_attack * home_defense * self.league_avg_goals
        
        return home_exp, away_exp
    
    def predict_proba(self, test_data, max_goals=10):
        """
        Predict match outcome probabilities.
        
        Args:
            test_data: DataFrame with home_team and away_team columns
            max_goals: Maximum goals to consider in probability calculation
            
        Returns:
            numpy array of shape (n_matches, 3) with [P(Home), P(Draw), P(Away)]
        """
        probabilities = []
        
        for _, match in test_data.iterrows():
            home_exp, away_exp = self.predict_expected_goals(
                match['home_team'], 
                match['away_team']
            )
            
            # Calculate outcome probabilities using bivariate Poisson
            home_win_prob = 0
            draw_prob = 0
            away_win_prob = 0
            
            for home_goals in range(max_goals + 1):
                for away_goals in range(max_goals + 1):
                    prob = poisson.pmf(home_goals, home_exp) * poisson.pmf(away_goals, away_exp)
                    
                    if home_goals > away_goals:
                        home_win_prob += prob
                    elif home_goals < away_goals:
                        away_win_prob += prob
                    else:
                        draw_prob += prob
            
            # Normalize
            total = home_win_prob + draw_prob + away_win_prob
            probabilities.append([
                home_win_prob / total,
                draw_prob / total,
                away_win_prob / total
            ])
        
        return np.array(probabilities)
    
    def predict(self, test_data):
        """
        Predict match outcomes (H/D/A).
        
        Args:
            test_data: DataFrame with home_team and away_team columns
            
        Returns:
            numpy array of predictions
        """
        probs = self.predict_proba(test_data)
        class_map = {0: 'H', 1: 'D', 2: 'A'}
        predictions = [class_map[idx] for idx in np.argmax(probs, axis=1)]
        return np.array(predictions)
    
    def get_team_ratings(self):
        """Get a DataFrame of team ratings sorted by overall strength."""
        ratings = pd.DataFrame({
            'Team': self.teams,
            'Attack': [self.attack_ratings[t] for t in self.teams],
            'Defense': [self.defense_ratings[t] for t in self.teams]
        })
        
        # Lower defense = better (concede fewer goals)
        # Higher attack = better (score more goals)
        # Overall strength: attack / defense
        ratings['Overall'] = ratings['Attack'] / ratings['Defense']
        ratings = ratings.sort_values('Overall', ascending=False)
        
        return ratings


# =============================================================================
# Elo Rating Model
# =============================================================================

class EloRatingModel:
    """
    Elo Rating System for football match prediction.
    
    Adapts the classic chess Elo system for football:
    - Each team has a rating (starting at base_rating)
    - Ratings update after each match based on result vs expectation
    - Home advantage is built into expected score calculation
    - K-factor controls rating volatility
    """
    
    def __init__(self, base_rating=1500, k_factor=32, home_advantage=100):
        """
        Initialize Elo rating model.
        
        Args:
            base_rating: Starting rating for new teams
            k_factor: How much ratings change per match (higher = more volatile)
            home_advantage: Rating points added to home team's expected score
        """
        self.base_rating = base_rating
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.ratings = {}
        self.rating_history = {}
        
    def _get_expected_score(self, rating_a, rating_b):
        """
        Calculate expected score for team A against team B.
        
        Uses the logistic curve: E = 1 / (1 + 10^((Rb - Ra) / 400))
        
        Returns:
            Expected score between 0 and 1
        """
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))
    
    def _get_actual_score(self, result, is_home):
        """
        Convert match result to actual score.
        
        Args:
            result: 'H' (home win), 'D' (draw), or 'A' (away win)
            is_home: Whether the team is the home team
            
        Returns:
            1.0 for win, 0.5 for draw, 0.0 for loss
        """
        if result == 'H':
            return 1.0 if is_home else 0.0
        elif result == 'A':
            return 0.0 if is_home else 1.0
        else:  # Draw
            return 0.5
    
    def _update_ratings(self, home_team, away_team, result):
        """Update ratings after a match."""
        # Get current ratings
        home_rating = self.ratings.get(home_team, self.base_rating)
        away_rating = self.ratings.get(away_team, self.base_rating)
        
        # Calculate expected scores (with home advantage)
        home_expected = self._get_expected_score(
            home_rating + self.home_advantage, 
            away_rating
        )
        away_expected = 1 - home_expected
        
        # Get actual scores
        home_actual = self._get_actual_score(result, is_home=True)
        away_actual = self._get_actual_score(result, is_home=False)
        
        # Update ratings
        self.ratings[home_team] = home_rating + self.k_factor * (home_actual - home_expected)
        self.ratings[away_team] = away_rating + self.k_factor * (away_actual - away_expected)
    
    def fit(self, train_data):
        """
        Fit the Elo model by processing matches chronologically.
        
        Args:
            train_data: DataFrame with home_team, away_team, result, date columns
        """
        print("Fitting Elo Rating Model...")
        
        # Ensure data is sorted by date
        train_data = train_data.copy()
        train_data['date'] = pd.to_datetime(train_data['date'])
        train_data = train_data.sort_values('date')
        
        # Initialize ratings for all teams
        all_teams = set(train_data['home_team']) | set(train_data['away_team'])
        self.ratings = {team: self.base_rating for team in all_teams}
        self.rating_history = {team: [(train_data['date'].min(), self.base_rating)] for team in all_teams}
        
        # Process each match
        for _, match in train_data.iterrows():
            home_team = match['home_team']
            away_team = match['away_team']
            result = match['result']
            date = match['date']
            
            # Update ratings
            self._update_ratings(home_team, away_team, result)
            
            # Store history
            self.rating_history[home_team].append((date, self.ratings[home_team]))
            self.rating_history[away_team].append((date, self.ratings[away_team]))
        
        print(f"  Teams: {len(self.ratings)}")
        print(f"  Matches processed: {len(train_data)}")
        print(f"  K-factor: {self.k_factor}")
        print(f"  Home advantage: {self.home_advantage} points")
        
        # Show top/bottom teams
        sorted_ratings = sorted(self.ratings.items(), key=lambda x: x[1], reverse=True)
        print(f"  Top 3: {', '.join([f'{t} ({r:.0f})' for t, r in sorted_ratings[:3]])}")
        print(f"  Bottom 3: {', '.join([f'{t} ({r:.0f})' for t, r in sorted_ratings[-3:]])}")
        
        return self
    
    def predict_proba(self, test_data):
        """
        Predict match outcome probabilities.
        
        Uses Elo ratings to calculate win/draw/loss probabilities.
        Draw probability is estimated based on rating difference.
        
        Returns:
            numpy array of shape (n_matches, 3) with [P(Home), P(Draw), P(Away)]
        """
        probabilities = []
        
        for _, match in test_data.iterrows():
            home_team = match['home_team']
            away_team = match['away_team']
            
            # Get ratings (use base rating for unknown teams)
            home_rating = self.ratings.get(home_team, self.base_rating)
            away_rating = self.ratings.get(away_team, self.base_rating)
            
            # Expected score with home advantage
            home_expected = self._get_expected_score(
                home_rating + self.home_advantage,
                away_rating
            )
            
            # Convert expected score to win/draw/loss probabilities
            # Draw probability is higher when teams are evenly matched
            rating_diff = abs(home_rating + self.home_advantage - away_rating)
            
            # Draw probability decreases as rating difference increases
            # Calibrated to historical EPL draw rate (~25%)
            base_draw_prob = 0.26
            draw_prob = base_draw_prob * np.exp(-rating_diff / 400)
            draw_prob = max(0.05, min(0.35, draw_prob))  # Clamp between 5-35%
            
            # Remaining probability split according to expected score
            remaining_prob = 1 - draw_prob
            home_prob = remaining_prob * home_expected
            away_prob = remaining_prob * (1 - home_expected)
            
            probabilities.append([home_prob, draw_prob, away_prob])
        
        return np.array(probabilities)
    
    def predict(self, test_data):
        """Predict match outcomes (H/D/A)."""
        probs = self.predict_proba(test_data)
        class_map = {0: 'H', 1: 'D', 2: 'A'}
        predictions = [class_map[idx] for idx in np.argmax(probs, axis=1)]
        return np.array(predictions)
    
    def get_team_ratings(self):
        """Get DataFrame of current team ratings."""
        ratings_df = pd.DataFrame([
            {'Team': team, 'Rating': rating}
            for team, rating in self.ratings.items()
        ])
        return ratings_df.sort_values('Rating', ascending=False).reset_index(drop=True)


# =============================================================================
# Logistic Regression Model
# =============================================================================

class LogisticRegressionModel:
    """
    Logistic Regression for match outcome prediction.
    
    Uses engineered features based on team historical performance:
    - Team attack/defense ratings from recent matches
    - Home/away form
    - Head-to-head records
    """
    
    def __init__(self, n_recent_matches=10, C=1.0):
        """
        Initialize logistic regression model.
        
        Args:
            n_recent_matches: Number of recent matches to calculate form
            C: Regularization strength (smaller = more regularization)
        """
        self.n_recent_matches = n_recent_matches
        self.C = C
        self.model = LogisticRegression(
            C=C, 
            max_iter=1000, 
            solver='lbfgs',
            random_state=42
        )
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.team_stats = {}
        
    def _calculate_team_stats(self, data):
        """Calculate historical statistics for each team."""
        teams = set(data['home_team'].unique()) | set(data['away_team'].unique())
        
        for team in teams:
            home_matches = data[data['home_team'] == team]
            away_matches = data[data['away_team'] == team]
            
            # Goals scored/conceded
            home_goals_scored = home_matches['home_goals'].sum()
            home_goals_conceded = home_matches['away_goals'].sum()
            away_goals_scored = away_matches['away_goals'].sum()
            away_goals_conceded = away_matches['home_goals'].sum()
            
            total_matches = len(home_matches) + len(away_matches)
            
            # Win rates
            home_wins = (home_matches['result'] == 'H').sum()
            away_wins = (away_matches['result'] == 'A').sum()
            home_draws = (home_matches['result'] == 'D').sum()
            away_draws = (away_matches['result'] == 'D').sum()
            
            self.team_stats[team] = {
                'total_matches': total_matches,
                'goals_scored': home_goals_scored + away_goals_scored,
                'goals_conceded': home_goals_conceded + away_goals_conceded,
                'attack_strength': (home_goals_scored + away_goals_scored) / max(total_matches, 1),
                'defense_strength': (home_goals_conceded + away_goals_conceded) / max(total_matches, 1),
                'home_win_rate': home_wins / max(len(home_matches), 1),
                'away_win_rate': away_wins / max(len(away_matches), 1),
                'draw_rate': (home_draws + away_draws) / max(total_matches, 1),
                'points_per_game': ((home_wins + away_wins) * 3 + home_draws + away_draws) / max(total_matches, 1)
            }
    
    def _calculate_recent_form(self, data, team, before_date, location='all'):
        """Calculate recent form for a team before a given date."""
        if location == 'home':
            team_matches = data[(data['home_team'] == team) & (data['date'] < before_date)]
            results = team_matches['result'].map({'H': 3, 'D': 1, 'A': 0})
        elif location == 'away':
            team_matches = data[(data['away_team'] == team) & (data['date'] < before_date)]
            results = team_matches['result'].map({'A': 3, 'D': 1, 'H': 0})
        else:
            home_matches = data[(data['home_team'] == team) & (data['date'] < before_date)]
            away_matches = data[(data['away_team'] == team) & (data['date'] < before_date)]
            home_results = home_matches['result'].map({'H': 3, 'D': 1, 'A': 0})
            away_results = away_matches['result'].map({'A': 3, 'D': 1, 'H': 0})
            
            all_matches = pd.concat([
                home_matches[['date']].assign(points=home_results),
                away_matches[['date']].assign(points=away_results)
            ]).sort_values('date', ascending=False)
            
            if len(all_matches) == 0:
                return 1.0  # Average form
            
            recent = all_matches.head(self.n_recent_matches)
            return recent['points'].mean() / 3.0  # Normalize to 0-1
        
        if len(results) == 0:
            return 1.0  # Average form
        
        recent = results.tail(self.n_recent_matches)
        return recent.mean() / 3.0  # Normalize to 0-1
    
    def _extract_features(self, data, train_data=None):
        """Extract features for each match."""
        features = []
        
        # Use train_data for historical stats, or data itself if training
        hist_data = train_data if train_data is not None else data
        
        for _, match in data.iterrows():
            home_team = match['home_team']
            away_team = match['away_team']
            match_date = match['date']
            
            # Get team stats (use defaults for unknown teams)
            home_stats = self.team_stats.get(home_team, {
                'attack_strength': 1.5, 'defense_strength': 1.5,
                'home_win_rate': 0.45, 'points_per_game': 1.5
            })
            away_stats = self.team_stats.get(away_team, {
                'attack_strength': 1.5, 'defense_strength': 1.5,
                'away_win_rate': 0.30, 'points_per_game': 1.5
            })
            
            # Recent form
            home_form = self._calculate_recent_form(hist_data, home_team, match_date, 'all')
            away_form = self._calculate_recent_form(hist_data, away_team, match_date, 'all')
            home_home_form = self._calculate_recent_form(hist_data, home_team, match_date, 'home')
            away_away_form = self._calculate_recent_form(hist_data, away_team, match_date, 'away')
            
            feature_vector = [
                # Attack/Defense ratings
                home_stats.get('attack_strength', 1.5),
                home_stats.get('defense_strength', 1.5),
                away_stats.get('attack_strength', 1.5),
                away_stats.get('defense_strength', 1.5),
                
                # Relative strength
                home_stats.get('attack_strength', 1.5) - away_stats.get('defense_strength', 1.5),
                away_stats.get('attack_strength', 1.5) - home_stats.get('defense_strength', 1.5),
                
                # Win rates
                home_stats.get('home_win_rate', 0.45),
                away_stats.get('away_win_rate', 0.30),
                
                # Points per game
                home_stats.get('points_per_game', 1.5),
                away_stats.get('points_per_game', 1.5),
                home_stats.get('points_per_game', 1.5) - away_stats.get('points_per_game', 1.5),
                
                # Recent form
                home_form,
                away_form,
                home_form - away_form,
                home_home_form,
                away_away_form,
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def fit(self, train_data):
        """Fit the logistic regression model."""
        print("Fitting Logistic Regression Model...")
        
        # Ensure date column is datetime
        train_data = train_data.copy()
        train_data['date'] = pd.to_datetime(train_data['date'])
        
        # Calculate team statistics from training data
        self._calculate_team_stats(train_data)
        print(f"  Teams: {len(self.team_stats)}")
        print(f"  Matches: {len(train_data)}")
        
        # Extract features
        X = self._extract_features(train_data)
        y = train_data['result'].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Fit model
        self.model.fit(X_scaled, y_encoded)
        
        # Store training data for form calculations
        self.train_data = train_data
        
        print(f"  Features: {X.shape[1]}")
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
        """Get feature importance from the model."""
        feature_names = [
            'Home Attack', 'Home Defense', 'Away Attack', 'Away Defense',
            'Home Attack Advantage', 'Away Attack Advantage',
            'Home Win Rate', 'Away Win Rate',
            'Home PPG', 'Away PPG', 'PPG Difference',
            'Home Form', 'Away Form', 'Form Difference',
            'Home Home Form', 'Away Away Form'
        ]
        
        # For multiclass, average absolute coefficients across classes
        importance = np.mean(np.abs(self.model.coef_), axis=0)
        
        return pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)


def evaluate_model(name, y_test, y_pred, probs=None):
    """Evaluate a model and print results."""
    accuracy = accuracy_score(y_test, y_pred)
    
    print("=" * 60)
    print(f"MODEL: {name.upper()}")
    print("=" * 60)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Away', 'Draw', 'Home'], zero_division=0))
    
    # Confusion matrix
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred, labels=['A', 'D', 'H'])
    print(cm)
    
    return accuracy


def plot_team_ratings(model, top_n=10):
    """Visualize team attack and defense ratings."""
    ratings = model.get_team_ratings()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Top attacking teams
    top_attack = ratings.nlargest(top_n, 'Attack')
    axes[0].barh(top_attack['Team'], top_attack['Attack'], color='#4ECDC4')
    axes[0].set_xlabel('Attack Rating')
    axes[0].set_title(f'Top {top_n} Attacking Teams')
    axes[0].axvline(x=1.0, color='red', linestyle='--', alpha=0.7, label='League Average')
    axes[0].legend()
    
    # Best defensive teams (lowest defense rating = best)
    top_defense = ratings.nsmallest(top_n, 'Defense')
    axes[1].barh(top_defense['Team'], top_defense['Defense'], color='#FF6B6B')
    axes[1].set_xlabel('Defense Rating (lower = better)')
    axes[1].set_title(f'Top {top_n} Defensive Teams')
    axes[1].axvline(x=1.0, color='red', linestyle='--', alpha=0.7, label='League Average')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('data/team_ratings.png', dpi=150)
    print("\nPlot saved to 'data/team_ratings.png'")
    plt.show()


# =============================================================================
# Main Execution
# =============================================================================

def main():
    """Run statistical models and evaluate performance."""
    print("=" * 70)
    print("FOOTBALL MATCH PREDICTION - STATISTICAL MODELS")
    print("=" * 70)
    
    # 1. Load and prepare data
    print("\n1. LOADING DATA")
    print("-" * 40)
    data = load_and_prepare_data()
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
    
    # Store results for comparison
    model_results = {}
    
    # 3. Train Poisson Regression Model
    print("\n3. TRAINING POISSON REGRESSION MODEL")
    print("-" * 40)
    
    poisson_model = PoissonRegressionModel(regularization=0.001)
    poisson_model.fit(train_data)
    
    # Make predictions
    poisson_pred = poisson_model.predict(test_data)
    poisson_probs = poisson_model.predict_proba(test_data)
    
    # Show sample predictions
    print("\nSample predictions (first 5 matches):")
    for i, (_, match) in enumerate(test_data.head().iterrows()):
        home_exp, away_exp = poisson_model.predict_expected_goals(
            match['home_team'], match['away_team']
        )
        print(f"  {match['home_team']} vs {match['away_team']}:")
        print(f"    Expected: {home_exp:.2f} - {away_exp:.2f}")
        print(f"    Probabilities: H={poisson_probs[i][0]:.1%}, D={poisson_probs[i][1]:.1%}, A={poisson_probs[i][2]:.1%}")
        print(f"    Prediction: {poisson_pred[i]}, Actual: {match['result']}")
    
    # 4. Train Logistic Regression Model
    print("\n4. TRAINING LOGISTIC REGRESSION MODEL")
    print("-" * 40)
    
    logistic_model = LogisticRegressionModel(n_recent_matches=10, C=1.0)
    logistic_model.fit(train_data)
    
    # Make predictions
    logistic_pred = logistic_model.predict(test_data)
    logistic_probs = logistic_model.predict_proba(test_data)
    
    # Show sample predictions
    print("\nSample predictions (first 5 matches):")
    for i, (_, match) in enumerate(test_data.head().iterrows()):
        print(f"  {match['home_team']} vs {match['away_team']}:")
        print(f"    Probabilities: H={logistic_probs[i][0]:.1%}, D={logistic_probs[i][1]:.1%}, A={logistic_probs[i][2]:.1%}")
        print(f"    Prediction: {logistic_pred[i]}, Actual: {match['result']}")
    
    # 5. Train Elo Rating Model
    print("\n5. TRAINING ELO RATING MODEL")
    print("-" * 40)
    
    elo_model = EloRatingModel(base_rating=1500, k_factor=32, home_advantage=100)
    elo_model.fit(train_data)
    
    # Make predictions
    elo_pred = elo_model.predict(test_data)
    elo_probs = elo_model.predict_proba(test_data)
    
    # Show sample predictions
    print("\nSample predictions (first 5 matches):")
    for i, (_, match) in enumerate(test_data.head().iterrows()):
        home_rating = elo_model.ratings.get(match['home_team'], 1500)
        away_rating = elo_model.ratings.get(match['away_team'], 1500)
        print(f"  {match['home_team']} ({home_rating:.0f}) vs {match['away_team']} ({away_rating:.0f}):")
        print(f"    Probabilities: H={elo_probs[i][0]:.1%}, D={elo_probs[i][1]:.1%}, A={elo_probs[i][2]:.1%}")
        print(f"    Prediction: {elo_pred[i]}, Actual: {match['result']}")
    
    # 6. Evaluate models
    print("\n6. MODEL EVALUATION")
    print("-" * 40)
    
    poisson_accuracy = evaluate_model("Poisson Regression", y_test, poisson_pred, poisson_probs)
    logistic_accuracy = evaluate_model("Logistic Regression", y_test, logistic_pred, logistic_probs)
    elo_accuracy = evaluate_model("Elo Rating", y_test, elo_pred, elo_probs)
    
    # 7. Feature Importance (Logistic Regression)
    print("\n7. FEATURE IMPORTANCE (Logistic Regression)")
    print("-" * 40)
    
    feature_importance = logistic_model.get_feature_importance()
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    # 8. Display team ratings
    print("\n8. TEAM RATINGS")
    print("-" * 40)
    
    print("\n--- Poisson Model (Attack/Defense) ---")
    ratings = poisson_model.get_team_ratings()
    print("\nTop 10 Teams by Overall Strength:")
    print(ratings.head(10).to_string(index=False))
    
    print("\n--- Elo Model ---")
    elo_ratings = elo_model.get_team_ratings()
    print("\nTop 10 Teams by Elo Rating:")
    print(elo_ratings.head(10).to_string(index=False))
    
    # 9. Compare with baseline
    print("\n9. COMPARISON WITH BASELINES")
    print("-" * 40)
    
    # Load baseline results
    try:
        with open('data/baseline_results.json', 'r') as f:
            baseline_results = json.load(f)
        
        best_baseline = baseline_results['always_home_baseline']['accuracy']
        
        print(f"\n{'Model':<25} {'Accuracy':>10} {'vs Baseline':>15}")
        print("-" * 50)
        print(f"{'Always Home (Baseline)':<25} {best_baseline:>10.2%} {'-':>15}")
        print(f"{'Poisson Regression':<25} {poisson_accuracy:>10.2%} {poisson_accuracy - best_baseline:>+15.2%}")
        print(f"{'Logistic Regression':<25} {logistic_accuracy:>10.2%} {logistic_accuracy - best_baseline:>+15.2%}")
        print(f"{'Elo Rating':<25} {elo_accuracy:>10.2%} {elo_accuracy - best_baseline:>+15.2%}")
        
        all_accuracies = {
            'Poisson': poisson_accuracy,
            'Logistic': logistic_accuracy,
            'Elo': elo_accuracy
        }
        best_model = max(all_accuracies, key=all_accuracies.get)
        best_accuracy = all_accuracies[best_model]
        
        print(f"\n🏆 Best Model: {best_model} with {best_accuracy:.2%} accuracy")
        
        if best_accuracy > best_baseline:
            print("✅ Best model BEATS the baseline!")
        else:
            print("❌ No model beats the baseline.")
            
    except FileNotFoundError:
        print("Baseline results not found. Run baseline_models.py first.")
        best_baseline = 0.4449
    
    # 10. Save results
    print("\n10. SAVING RESULTS")
    print("-" * 40)
    
    model_results = {
        'poisson_regression': {
            'accuracy': poisson_accuracy,
            'home_advantage': poisson_model.home_advantage,
            'league_avg_goals': poisson_model.league_avg_goals,
            'n_teams': poisson_model.n_teams
        },
        'logistic_regression': {
            'accuracy': logistic_accuracy,
            'n_features': 16,
            'regularization_C': logistic_model.C,
            'n_recent_matches': logistic_model.n_recent_matches
        },
        'elo_rating': {
            'accuracy': elo_accuracy,
            'k_factor': elo_model.k_factor,
            'home_advantage': elo_model.home_advantage,
            'base_rating': elo_model.base_rating
        },
        'test_set_info': {
            'n_samples': len(y_test),
            'date_range': f"{test_data['date'].min().date()} to {test_data['date'].max().date()}"
        }
    }
    
    with open('data/statistical_model_results.json', 'w') as f:
        json.dump(model_results, f, indent=2)
    
    print("Results saved to 'data/statistical_model_results.json'")
    
    # 11. Generate visualizations
    print("\n11. GENERATING VISUALIZATIONS")
    print("-" * 40)
    
    plot_team_ratings(poisson_model)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"""
Statistical Models Results:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

POISSON REGRESSION:
• Accuracy: {poisson_accuracy:.2%}
• Home Advantage Factor: {poisson_model.home_advantage:.3f}
• League Average Goals: {poisson_model.league_avg_goals:.3f}
• Approach: Models expected goals using team attack/defense ratings

LOGISTIC REGRESSION:
• Accuracy: {logistic_accuracy:.2%}
• Features Used: 16 (team stats, form, head-to-head)
• Approach: Standard ML classification with engineered features

ELO RATING:
• Accuracy: {elo_accuracy:.2%}
• K-Factor: {elo_model.k_factor}
• Home Advantage: {elo_model.home_advantage} rating points
• Approach: Dynamic team ratings updated after each match

COMPARISON:
• Best Baseline (Always Home): {best_baseline:.2%}
• Poisson Improvement: {poisson_accuracy - best_baseline:+.2%}
• Logistic Improvement: {logistic_accuracy - best_baseline:+.2%}
• Elo Improvement: {elo_accuracy - best_baseline:+.2%}

NEXT STEPS:
1. Implement Dixon-Coles adjustment for low-scoring games
2. Add time-decay weighting for recent matches
3. Try ensemble methods combining all models
4. Add betting odds as features
    """)
    
    return {
        'poisson': (poisson_model, poisson_accuracy),
        'logistic': (logistic_model, logistic_accuracy),
        'elo': (elo_model, elo_accuracy)
    }


if __name__ == "__main__":
    results = main()
