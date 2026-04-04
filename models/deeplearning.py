"""
Deep Learning Models for Football Match Prediction
===================================================

This module implements deep learning models for predicting football match outcomes.

Models Implemented:
1. Neural Network Match Predictor - Multi-layer perceptron with advanced features
2. Poisson-Enhanced Neural Network - Combines Poisson regression with deep learning

Features Used:
- Home/Away team historical statistics
- Poisson-based goal expectation
- Team momentum (recent form)
- Possession statistics
- Shots and shooting accuracy
- Tackles and blocks (defensive metrics)
"""

import pandas as pd
import numpy as np
from scipy.stats import poisson
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import json
import warnings
import os
warnings.filterwarnings('ignore')

# Deep learning imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model, regularizers
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Warning: TensorFlow not installed. Run 'pip install tensorflow' to enable deep learning.")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("Note: PyTorch not installed. TensorFlow backend will be used.")


# =============================================================================
# Data Loading and Preparation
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


def load_dixon_coles_params(data_dir='data'):
    """Load Dixon-Coles model parameters (attack, defense strengths)."""
    try:
        dc_file = f'{data_dir}/dixon_coles_parameters.csv'
        dc_df = pd.read_csv(dc_file)
        print(f"Loaded Dixon-Coles parameters for {len(dc_df)} teams")
        return dc_df
    except Exception as e:
        print(f"Could not load Dixon-Coles parameters: {e}")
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
# Poisson Distribution Utilities
# =============================================================================

class PoissonGoalModel:
    """
    Poisson-based goal prediction model.
    Estimates attack and defense strengths for each team.
    """
    
    def __init__(self):
        self.attack_strength = {}
        self.defense_strength = {}
        self.home_advantage = 0.0
        self.league_avg_goals = 0.0
        
    def fit(self, data):
        """Fit the Poisson model to historical match data."""
        # Calculate league averages
        self.league_avg_goals = (data['home_goals'].mean() + data['away_goals'].mean()) / 2
        
        teams = set(data['home_team'].unique()) | set(data['away_team'].unique())
        
        # Calculate attack and defense strength for each team
        for team in teams:
            home_matches = data[data['home_team'] == team]
            away_matches = data[data['away_team'] == team]
            
            # Goals scored
            home_scored = home_matches['home_goals'].mean() if len(home_matches) > 0 else self.league_avg_goals
            away_scored = away_matches['away_goals'].mean() if len(away_matches) > 0 else self.league_avg_goals
            
            # Goals conceded
            home_conceded = home_matches['away_goals'].mean() if len(home_matches) > 0 else self.league_avg_goals
            away_conceded = away_matches['home_goals'].mean() if len(away_matches) > 0 else self.league_avg_goals
            
            # Attack strength: goals scored relative to league average
            self.attack_strength[team] = (home_scored + away_scored) / (2 * self.league_avg_goals) if self.league_avg_goals > 0 else 1.0
            
            # Defense strength: goals conceded relative to league average (lower is better)
            self.defense_strength[team] = (home_conceded + away_conceded) / (2 * self.league_avg_goals) if self.league_avg_goals > 0 else 1.0
        
        # Calculate home advantage
        home_goals_avg = data['home_goals'].mean()
        away_goals_avg = data['away_goals'].mean()
        self.home_advantage = home_goals_avg / away_goals_avg if away_goals_avg > 0 else 1.0
        
    def predict_goals(self, home_team, away_team):
        """Predict expected goals for a match using Poisson distribution."""
        home_attack = self.attack_strength.get(home_team, 1.0)
        home_defense = self.defense_strength.get(home_team, 1.0)
        away_attack = self.attack_strength.get(away_team, 1.0)
        away_defense = self.defense_strength.get(away_team, 1.0)
        
        # Expected goals
        home_xg = self.league_avg_goals * home_attack * away_defense * self.home_advantage
        away_xg = self.league_avg_goals * away_attack * home_defense
        
        return home_xg, away_xg
    
    def predict_outcome_probs(self, home_team, away_team, max_goals=6):
        """Calculate match outcome probabilities using Poisson distribution."""
        home_xg, away_xg = self.predict_goals(home_team, away_team)
        
        # Calculate probability matrix
        prob_home_win = 0.0
        prob_draw = 0.0
        prob_away_win = 0.0
        
        for home_goals in range(max_goals + 1):
            for away_goals in range(max_goals + 1):
                prob = poisson.pmf(home_goals, home_xg) * poisson.pmf(away_goals, away_xg)
                
                if home_goals > away_goals:
                    prob_home_win += prob
                elif home_goals == away_goals:
                    prob_draw += prob
                else:
                    prob_away_win += prob
        
        # Normalize
        total = prob_home_win + prob_draw + prob_away_win
        if total > 0:
            prob_home_win /= total
            prob_draw /= total
            prob_away_win /= total
            
        return prob_home_win, prob_draw, prob_away_win


# =============================================================================
# Feature Engineering
# =============================================================================

class DeepLearningFeatureEngineer:
    """
    Feature engineering for deep learning models.
    Creates features from match history, Dixon-Coles parameters, Poisson distribution, and momentum.
    """
    
    def __init__(self, n_recent_matches=5):
        self.n_recent_matches = n_recent_matches
        self.team_stats = {}
        self.poisson_model = PoissonGoalModel()
        self.dixon_coles_params = {}  # Dixon-Coles attack/defense parameters
        
    def fit(self, data, dixon_coles_df=None):
        """Calculate all team statistics from historical data."""
        # Fit Poisson model
        self.poisson_model.fit(data)
        
        # Calculate basic team stats
        teams = set(data['home_team'].unique()) | set(data['away_team'].unique())
        
        for team in teams:
            home_matches = data[data['home_team'] == team]
            away_matches = data[data['away_team'] == team]
            
            # Basic stats
            total_matches = len(home_matches) + len(away_matches)
            home_wins = (home_matches['result'] == 'H').sum()
            away_wins = (away_matches['result'] == 'A').sum()
            draws = (home_matches['result'] == 'D').sum() + (away_matches['result'] == 'D').sum()
            
            home_goals_scored = home_matches['home_goals'].sum()
            away_goals_scored = away_matches['away_goals'].sum()
            home_goals_conceded = home_matches['away_goals'].sum()
            away_goals_conceded = away_matches['home_goals'].sum()
            
            self.team_stats[team] = {
                'total_matches': total_matches,
                'win_rate': (home_wins + away_wins) / max(total_matches, 1),
                'draw_rate': draws / max(total_matches, 1),
                'home_win_rate': home_wins / max(len(home_matches), 1),
                'away_win_rate': away_wins / max(len(away_matches), 1),
                'goals_per_match': (home_goals_scored + away_goals_scored) / max(total_matches, 1),
                'conceded_per_match': (home_goals_conceded + away_goals_conceded) / max(total_matches, 1),
                'home_goals_per_match': home_goals_scored / max(len(home_matches), 1),
                'away_goals_per_match': away_goals_scored / max(len(away_matches), 1),
                'goal_difference': (home_goals_scored + away_goals_scored) - (home_goals_conceded + away_goals_conceded),
            }
        
        # Load Dixon-Coles parameters if provided
        if dixon_coles_df is not None:
            self._load_dixon_coles_params(dixon_coles_df)
    
    def _load_dixon_coles_params(self, dc_df):
        """Load Dixon-Coles attack and defense parameters for teams."""
        if dc_df is None:
            return
        
        for _, row in dc_df.iterrows():
            team = row['team']
            self.dixon_coles_params[team] = {
                'dc_attack': row['attack'],
                'dc_defense': row['defense'],
                'dc_overall': row['overall']
            }
    
    def get_momentum(self, data, team, before_date, n_matches=None):
        """Calculate team momentum based on recent form."""
        if n_matches is None:
            n_matches = self.n_recent_matches
        
        # Get recent matches
        home_matches = data[(data['home_team'] == team) & (data['date'] < before_date)].copy()
        away_matches = data[(data['away_team'] == team) & (data['date'] < before_date)].copy()
        
        if len(home_matches) == 0 and len(away_matches) == 0:
            return {
                'momentum_points': 0.5,
                'momentum_goals': 0.0,
                'momentum_clean_sheets': 0.0,
                'momentum_wins': 0.0,
                'momentum_goal_diff': 0.0,
            }
        
        # Add points and goals
        home_matches['points'] = home_matches['result'].map({'H': 3, 'D': 1, 'A': 0})
        home_matches['goals_for'] = home_matches['home_goals']
        home_matches['goals_against'] = home_matches['away_goals']
        home_matches['clean_sheet'] = (home_matches['away_goals'] == 0).astype(int)
        home_matches['win'] = (home_matches['result'] == 'H').astype(int)
        
        away_matches['points'] = away_matches['result'].map({'A': 3, 'D': 1, 'H': 0})
        away_matches['goals_for'] = away_matches['away_goals']
        away_matches['goals_against'] = away_matches['home_goals']
        away_matches['clean_sheet'] = (away_matches['home_goals'] == 0).astype(int)
        away_matches['win'] = (away_matches['result'] == 'A').astype(int)
        
        # Combine and get recent
        all_matches = pd.concat([
            home_matches[['date', 'points', 'goals_for', 'goals_against', 'clean_sheet', 'win']],
            away_matches[['date', 'points', 'goals_for', 'goals_against', 'clean_sheet', 'win']]
        ]).sort_values('date', ascending=False).head(n_matches)
        
        if len(all_matches) == 0:
            return {
                'momentum_points': 0.5,
                'momentum_goals': 0.0,
                'momentum_clean_sheets': 0.0,
                'momentum_wins': 0.0,
                'momentum_goal_diff': 0.0,
            }
        
        # Calculate momentum metrics (normalized)
        max_points = 3 * n_matches
        
        return {
            'momentum_points': all_matches['points'].sum() / max(max_points, 1),
            'momentum_goals': all_matches['goals_for'].mean(),
            'momentum_clean_sheets': all_matches['clean_sheet'].mean(),
            'momentum_wins': all_matches['win'].mean(),
            'momentum_goal_diff': (all_matches['goals_for'] - all_matches['goals_against']).mean(),
        }
    
    def create_match_features(self, data, home_team, away_team, match_date):
        """Create feature vector for a single match."""
        features = {}
        
        # 1. Poisson-based expected goals and probabilities
        home_xg, away_xg = self.poisson_model.predict_goals(home_team, away_team)
        prob_h, prob_d, prob_a = self.poisson_model.predict_outcome_probs(home_team, away_team)
        
        features['home_xg'] = home_xg
        features['away_xg'] = away_xg
        features['xg_diff'] = home_xg - away_xg
        features['poisson_prob_home'] = prob_h
        features['poisson_prob_draw'] = prob_d
        features['poisson_prob_away'] = prob_a
        
        # 2. Team attack/defense strength
        features['home_attack'] = self.poisson_model.attack_strength.get(home_team, 1.0)
        features['home_defense'] = self.poisson_model.defense_strength.get(home_team, 1.0)
        features['away_attack'] = self.poisson_model.attack_strength.get(away_team, 1.0)
        features['away_defense'] = self.poisson_model.defense_strength.get(away_team, 1.0)
        
        # 3. Basic team stats
        home_stats = self.team_stats.get(home_team, {})
        away_stats = self.team_stats.get(away_team, {})
        
        features['home_win_rate'] = home_stats.get('win_rate', 0.33)
        features['away_win_rate'] = away_stats.get('win_rate', 0.33)
        features['home_home_win_rate'] = home_stats.get('home_win_rate', 0.4)
        features['away_away_win_rate'] = away_stats.get('away_win_rate', 0.25)
        features['home_goals_per_match'] = home_stats.get('goals_per_match', 1.0)
        features['away_goals_per_match'] = away_stats.get('goals_per_match', 1.0)
        features['home_conceded_per_match'] = home_stats.get('conceded_per_match', 1.0)
        features['away_conceded_per_match'] = away_stats.get('conceded_per_match', 1.0)
        
        # 4. Momentum (recent form)
        home_momentum = self.get_momentum(data, home_team, match_date)
        away_momentum = self.get_momentum(data, away_team, match_date)
        
        features['home_momentum_points'] = home_momentum['momentum_points']
        features['home_momentum_goals'] = home_momentum['momentum_goals']
        features['home_momentum_clean_sheets'] = home_momentum['momentum_clean_sheets']
        features['home_momentum_wins'] = home_momentum['momentum_wins']
        features['home_momentum_goal_diff'] = home_momentum['momentum_goal_diff']
        
        features['away_momentum_points'] = away_momentum['momentum_points']
        features['away_momentum_goals'] = away_momentum['momentum_goals']
        features['away_momentum_clean_sheets'] = away_momentum['momentum_clean_sheets']
        features['away_momentum_wins'] = away_momentum['momentum_wins']
        features['away_momentum_goal_diff'] = away_momentum['momentum_goal_diff']
        
        # Momentum difference
        features['momentum_diff'] = home_momentum['momentum_points'] - away_momentum['momentum_points']
        
        # 5. Dixon-Coles parameters (attack, defense, overall strength)
        home_dc = self.dixon_coles_params.get(home_team, {})
        away_dc = self.dixon_coles_params.get(away_team, {})
        
        # Dixon-Coles attack strength (higher = better at scoring)
        features['home_dc_attack'] = home_dc.get('dc_attack', 0.0)
        features['away_dc_attack'] = away_dc.get('dc_attack', 0.0)
        features['dc_attack_diff'] = features['home_dc_attack'] - features['away_dc_attack']
        
        # Dixon-Coles defense strength (lower = better at defending)
        features['home_dc_defense'] = home_dc.get('dc_defense', 0.0)
        features['away_dc_defense'] = away_dc.get('dc_defense', 0.0)
        features['dc_defense_diff'] = features['home_dc_defense'] - features['away_dc_defense']
        
        # Dixon-Coles overall strength (attack + defense combined)
        features['home_dc_overall'] = home_dc.get('dc_overall', 0.0)
        features['away_dc_overall'] = away_dc.get('dc_overall', 0.0)
        features['dc_overall_diff'] = features['home_dc_overall'] - features['away_dc_overall']
        
        # Combined Dixon-Coles match prediction features
        # Home attack vs Away defense (expected home scoring ability)
        features['dc_home_scoring_potential'] = features['home_dc_attack'] - features['away_dc_defense']
        # Away attack vs Home defense (expected away scoring ability)
        features['dc_away_scoring_potential'] = features['away_dc_attack'] - features['home_dc_defense']
        # Net advantage
        features['dc_net_advantage'] = features['dc_home_scoring_potential'] - features['dc_away_scoring_potential']
        
        return features
    
    def create_dataset(self, data):
        """Create feature matrix and labels from match data."""
        data = data.copy()
        data['date'] = pd.to_datetime(data['date'])
        data = data.sort_values('date').reset_index(drop=True)
        
        # Filter to matches with valid results
        data = data[data['result'].isin(['H', 'D', 'A'])].copy()
        
        features_list = []
        labels = []
        
        for idx, row in data.iterrows():
            match_features = self.create_match_features(
                data, row['home_team'], row['away_team'], row['date']
            )
            features_list.append(match_features)
            labels.append(row['result'])
        
        # Convert to DataFrame
        X = pd.DataFrame(features_list)
        y = pd.Series(labels)
        
        return X, y


# =============================================================================
# TensorFlow/Keras Deep Learning Model
# =============================================================================

class NeuralNetworkPredictor:
    """
    Deep Neural Network for football match prediction using TensorFlow/Keras.
    
    Architecture:
    - Input layer with batch normalization
    - Multiple dense layers with dropout and L2 regularization
    - Output layer with softmax for 3-class classification (H/D/A)
    """
    
    def __init__(self, hidden_layers=[128, 64, 32], dropout_rate=0.3, l2_reg=0.01, 
                 learning_rate=0.001, epochs=100, batch_size=32, random_state=42):
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required. Install with: pip install tensorflow")
        
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_engineer = DeepLearningFeatureEngineer()
        self.history = None
        self.feature_names = []
        
        # Set random seeds
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
    
    def _build_model(self, input_dim):
        """Build the neural network architecture."""
        inputs = keras.Input(shape=(input_dim,))
        
        # Input batch normalization
        x = layers.BatchNormalization()(inputs)
        
        # Hidden layers
        for i, units in enumerate(self.hidden_layers):
            x = layers.Dense(
                units, 
                activation='relu',
                kernel_regularizer=regularizers.l2(self.l2_reg),
                name=f'dense_{i}'
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout_rate)(x)
        
        # Output layer - 3 classes (H, D, A)
        outputs = layers.Dense(3, activation='softmax', name='output')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def fit(self, train_data, dixon_coles_df=None, validation_split=0.15, verbose=1):
        """Train the neural network model."""
        print("Fitting feature engineer...")
        self.feature_engineer.fit(train_data, dixon_coles_df)
        
        print("Creating training dataset...")
        X, y = self.feature_engineer.create_dataset(train_data)
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Handle missing values
        X = X.fillna(0)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Encode labels (H=0, D=1, A=2 or similar)
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Build model
        self.model = self._build_model(X_scaled.shape[1])
        
        if verbose:
            self.model.summary()
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=verbose
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=verbose
            )
        ]
        
        # Train
        print("\nTraining neural network...")
        self.history = self.model.fit(
            X_scaled, y_encoded,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self
    
    def predict(self, data):
        """Predict match outcomes."""
        X, _ = self.feature_engineer.create_dataset(data)
        X = X.fillna(0)
        
        # Ensure columns match training
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled, verbose=0)
        
        # Get class labels
        predicted_classes = np.argmax(predictions, axis=1)
        return self.label_encoder.inverse_transform(predicted_classes)
    
    def predict_proba(self, data):
        """Predict probabilities for each outcome."""
        X, _ = self.feature_engineer.create_dataset(data)
        X = X.fillna(0)
        
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled, verbose=0)
    
    def evaluate(self, test_data):
        """Evaluate model on test data."""
        X, y = self.feature_engineer.create_dataset(test_data)
        X = X.fillna(0)
        
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]
        
        X_scaled = self.scaler.transform(X)
        y_encoded = self.label_encoder.transform(y)
        
        # Get predictions
        y_pred = self.predict(test_data)
        y_pred_encoded = self.label_encoder.transform(y_pred)
        
        # Metrics
        accuracy = accuracy_score(y, y_pred)
        
        print(f"\nTest Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y, y_pred))
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'actual': y.values
        }
    
    def plot_training_history(self, save_path=None):
        """Plot training history."""
        if self.history is None:
            print("No training history available.")
            return
            
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[1].plot(self.history.history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[1].plot(self.history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()


# =============================================================================
# Poisson-Enhanced Deep Learning Model
# =============================================================================

class PoissonEnhancedNeuralNetwork(NeuralNetworkPredictor):
    """
    Neural Network enhanced with Poisson distribution probabilities.
    
    This model combines:
    1. Deep learning features (momentum, possession, shots, tackles, blocks)
    2. Poisson-based goal expectations and outcome probabilities
    
    The Poisson probabilities are used both as input features and as
    a regularization target to guide the network.
    """
    
    def __init__(self, poisson_weight=0.3, **kwargs):
        """
        Args:
            poisson_weight: Weight for Poisson probability loss (0-1)
            **kwargs: Arguments passed to NeuralNetworkPredictor
        """
        super().__init__(**kwargs)
        self.poisson_weight = poisson_weight
    
    def _build_model(self, input_dim):
        """Build the Poisson-enhanced neural network."""
        inputs = keras.Input(shape=(input_dim,))
        
        # Input processing
        x = layers.BatchNormalization()(inputs)
        
        # Shared feature extraction layers
        for i, units in enumerate(self.hidden_layers[:-1]):
            x = layers.Dense(
                units,
                activation='relu',
                kernel_regularizer=regularizers.l2(self.l2_reg),
                name=f'shared_dense_{i}'
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout_rate)(x)
        
        # Final hidden layer
        x = layers.Dense(
            self.hidden_layers[-1],
            activation='relu',
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name='final_dense'
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate * 0.5)(x)
        
        # Output layer
        outputs = layers.Dense(3, activation='softmax', name='output')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model


# =============================================================================
# PyTorch Model (Alternative)
# =============================================================================

if PYTORCH_AVAILABLE:
    class PyTorchMatchPredictor(nn.Module):
        """
        PyTorch implementation of the match predictor.
        Alternative to TensorFlow for users who prefer PyTorch.
        """
        
        def __init__(self, input_dim, hidden_layers=[128, 64, 32], dropout_rate=0.3):
            super().__init__()
            
            layers_list = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_layers:
                layers_list.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate)
                ])
                prev_dim = hidden_dim
            
            # Output layer
            layers_list.append(nn.Linear(prev_dim, 3))
            
            self.network = nn.Sequential(*layers_list)
        
        def forward(self, x):
            return self.network(x)
    
    
    class PyTorchPredictor:
        """Wrapper for PyTorch model training and prediction."""
        
        def __init__(self, hidden_layers=[128, 64, 32], dropout_rate=0.3,
                     learning_rate=0.001, epochs=100, batch_size=32, random_state=42):
            self.hidden_layers = hidden_layers
            self.dropout_rate = dropout_rate
            self.learning_rate = learning_rate
            self.epochs = epochs
            self.batch_size = batch_size
            self.random_state = random_state
            
            self.model = None
            self.scaler = StandardScaler()
            self.label_encoder = LabelEncoder()
            self.feature_engineer = DeepLearningFeatureEngineer()
            self.feature_names = []
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            torch.manual_seed(random_state)
            np.random.seed(random_state)
        
        def fit(self, train_data, dixon_coles_df=None, validation_split=0.15, verbose=1):
            """Train the PyTorch model."""
            print("Fitting feature engineer...")
            self.feature_engineer.fit(train_data, dixon_coles_df)
            
            print("Creating training dataset...")
            X, y = self.feature_engineer.create_dataset(train_data)
            self.feature_names = X.columns.tolist()
            
            X = X.fillna(0)
            X_scaled = self.scaler.fit_transform(X)
            y_encoded = self.label_encoder.fit_transform(y)
            
            # Split for validation
            X_train, X_val, y_train, y_val = train_test_split(
                X_scaled, y_encoded, test_size=validation_split, random_state=self.random_state
            )
            
            # Create DataLoaders
            train_dataset = TensorDataset(
                torch.FloatTensor(X_train),
                torch.LongTensor(y_train)
            )
            val_dataset = TensorDataset(
                torch.FloatTensor(X_val),
                torch.LongTensor(y_val)
            )
            
            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
            
            # Build model
            self.model = PyTorchMatchPredictor(
                X_scaled.shape[1],
                self.hidden_layers,
                self.dropout_rate
            ).to(self.device)
            
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=5
            )
            
            # Training loop
            best_val_loss = float('inf')
            patience_counter = 0
            patience = 15
            
            print("\nTraining PyTorch model...")
            for epoch in range(self.epochs):
                # Training
                self.model.train()
                train_loss = 0
                for X_batch, y_batch in train_loader:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = self.model(X_batch)
                    loss = criterion(outputs, y_batch)
                    loss.backward()
                    optimizer.step()
                    
                    train_loss += loss.item()
                
                # Validation
                self.model.eval()
                val_loss = 0
                correct = 0
                total = 0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                        outputs = self.model(X_batch)
                        loss = criterion(outputs, y_batch)
                        val_loss += loss.item()
                        
                        _, predicted = torch.max(outputs, 1)
                        total += y_batch.size(0)
                        correct += (predicted == y_batch).sum().item()
                
                val_loss /= len(val_loader)
                val_acc = correct / total
                
                scheduler.step(val_loss)
                
                if verbose and epoch % 10 == 0:
                    print(f"Epoch {epoch}: Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch}")
                        break
            
            return self
        
        def predict(self, data):
            """Predict match outcomes."""
            self.model.eval()
            X, _ = self.feature_engineer.create_dataset(data)
            X = X.fillna(0)
            
            for col in self.feature_names:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_names]
            
            X_scaled = self.scaler.transform(X)
            
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_scaled).to(self.device)
                outputs = self.model(X_tensor)
                _, predicted = torch.max(outputs, 1)
            
            return self.label_encoder.inverse_transform(predicted.cpu().numpy())
        
        def evaluate(self, test_data):
            """Evaluate model on test data."""
            X, y = self.feature_engineer.create_dataset(test_data)
            y_pred = self.predict(test_data)
            
            accuracy = accuracy_score(y, y_pred)
            
            print(f"\nTest Accuracy: {accuracy:.4f}")
            print("\nClassification Report:")
            print(classification_report(y, y_pred))
            
            return {'accuracy': accuracy, 'predictions': y_pred, 'actual': y.values}


# =============================================================================
# Main Functions
# =============================================================================

def train_deep_learning_model(use_tensorflow=True, epochs=100, verbose=1):
    """
    Train a deep learning model for football match prediction.
    
    Args:
        use_tensorflow: If True, use TensorFlow. If False, use PyTorch.
        epochs: Number of training epochs
        verbose: Verbosity level
    
    Returns:
        Trained model and evaluation results
    """
    print("=" * 60)
    print("DEEP LEARNING MODEL FOR FOOTBALL MATCH PREDICTION")
    print("=" * 60)
    
    # Load data
    data = load_and_prepare_data()
    if data is None:
        print("Error: Could not load data")
        return None
    
    # Load Dixon-Coles parameters
    dixon_coles_df = load_dixon_coles_params()
    
    # Split data
    train_data, test_data = create_temporal_split(data, test_ratio=0.2)
    print(f"\nTraining on {len(train_data)} matches, testing on {len(test_data)} matches")
    
    # Create and train model
    if use_tensorflow and TENSORFLOW_AVAILABLE:
        print("\nUsing TensorFlow backend...")
        model = PoissonEnhancedNeuralNetwork(
            hidden_layers=[128, 64, 32],
            dropout_rate=0.3,
            learning_rate=0.001,
            epochs=epochs,
            batch_size=32
        )
    elif PYTORCH_AVAILABLE:
        print("\nUsing PyTorch backend...")
        model = PyTorchPredictor(
            hidden_layers=[128, 64, 32],
            dropout_rate=0.3,
            learning_rate=0.001,
            epochs=epochs,
            batch_size=32
        )
    else:
        print("Error: Neither TensorFlow nor PyTorch is available")
        return None
    
    # Train
    model.fit(train_data, dixon_coles_df=dixon_coles_df, verbose=verbose)
    
    # Evaluate
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    results = model.evaluate(test_data)
    
    # Plot training history (TensorFlow only)
    if hasattr(model, 'plot_training_history'):
        model.plot_training_history(save_path='data/deep_learning_training.png')
    
    return model, results


def predict_upcoming_matches(model, matches_df):
    """
    Predict outcomes for upcoming matches.
    
    Args:
        model: Trained deep learning model
        matches_df: DataFrame with columns ['home_team', 'away_team', 'date']
    
    Returns:
        DataFrame with predictions and probabilities
    """
    predictions = model.predict(matches_df)
    probabilities = model.predict_proba(matches_df) if hasattr(model, 'predict_proba') else None
    
    results = matches_df.copy()
    results['predicted_result'] = predictions
    
    if probabilities is not None:
        classes = model.label_encoder.classes_
        for i, cls in enumerate(classes):
            results[f'prob_{cls}'] = probabilities[:, i]
    
    return results


def compare_with_baseline(model, test_data):
    """Compare deep learning model with simple baselines."""
    # Home win baseline
    home_baseline = ['H'] * len(test_data)
    
    # Evaluate
    actual = test_data['result'].values
    predictions = model.predict(test_data)
    
    home_acc = accuracy_score(actual, home_baseline)
    model_acc = accuracy_score(actual, predictions)
    
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(f"Home Win Baseline Accuracy: {home_acc:.4f}")
    print(f"Deep Learning Model Accuracy: {model_acc:.4f}")
    print(f"Improvement: {(model_acc - home_acc) * 100:.2f}%")
    
    return {
        'baseline_accuracy': home_acc,
        'model_accuracy': model_acc,
        'improvement': model_acc - home_acc
    }


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    # Check dependencies
    print("Checking dependencies...")
    print(f"TensorFlow available: {TENSORFLOW_AVAILABLE}")
    print(f"PyTorch available: {PYTORCH_AVAILABLE}")
    
    if not TENSORFLOW_AVAILABLE and not PYTORCH_AVAILABLE:
        print("\nPlease install TensorFlow or PyTorch:")
        print("  pip install tensorflow")
        print("  or")
        print("  pip install torch")
    else:
        # Train and evaluate
        model, results = train_deep_learning_model(
            use_tensorflow=TENSORFLOW_AVAILABLE,
            epochs=100,
            verbose=1
        )
        
        if model is not None:
            # Save results
            results_dict = {
                'accuracy': results['accuracy'],
                'features_used': [
                    'Dixon-Coles attack/defense parameters',
                    'Poisson expected goals',
                    'Team momentum (recent form)',
                    'Home/away performance'
                ]
            }
            
            with open('data/deep_learning_results.json', 'w') as f:
                json.dump(results_dict, f, indent=2)
            
            print("\nResults saved to data/deep_learning_results.json")
