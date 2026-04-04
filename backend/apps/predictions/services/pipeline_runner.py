"""
Pipeline runner for the toolbox.

Takes a PipelineConfig and executes the full train-evaluate cycle.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, log_loss, confusion_matrix

from .features import get_match_dataframe, build_feature_matrix

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


class PipelineRunner:
    def __init__(self, pipeline_config):
        self.config = pipeline_config

    def execute(self):
        df = get_match_dataframe()
        if df.empty:
            raise ValueError("No match data available in the database.")

        X, y = build_feature_matrix(df, feature_set=self.config.feature_set)

        # Temporal split
        split_idx = int(len(X) * (1 - self.config.test_ratio))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        le = LabelEncoder()
        y_train_enc = le.fit_transform(y_train)
        y_test_enc = le.transform(y_test)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = self._build_model()
        model.fit(X_train_scaled, y_train_enc)

        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)

        acc = accuracy_score(y_test_enc, y_pred)
        classes = le.classes_

        prec = precision_score(y_test_enc, y_pred, average=None, labels=range(len(classes)), zero_division=0)
        prec_map = {}
        for i, cls in enumerate(classes):
            prec_map[f'precision_{cls.lower()}'] = float(prec[i])

        try:
            ll = float(log_loss(y_test_enc, y_proba))
        except Exception:
            ll = None

        cm = confusion_matrix(y_test_enc, y_pred).tolist()

        # Feature importance (for tree-based models)
        fi = {}
        if hasattr(model, 'feature_importances_'):
            for name, imp in sorted(zip(X.columns, model.feature_importances_), key=lambda x: -x[1]):
                fi[name] = float(imp)

        return {
            'accuracy': float(acc),
            'total_predictions': len(y_test),
            'precision_home': prec_map.get('precision_h'),
            'precision_draw': prec_map.get('precision_d'),
            'precision_away': prec_map.get('precision_a'),
            'log_loss': ll,
            'confusion_matrix': cm,
            'feature_importance': fi,
        }

    def _build_model(self):
        params = self.config.parameters or {}
        model_type = self.config.model_type

        if model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=params.get('n_estimators', 100),
                max_depth=params.get('max_depth', 10),
                min_samples_split=params.get('min_samples_split', 5),
                random_state=42,
                n_jobs=-1,
            )
        elif model_type == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ValueError("XGBoost is not installed.")
            return xgb.XGBClassifier(
                n_estimators=params.get('n_estimators', 100),
                max_depth=params.get('max_depth', 6),
                learning_rate=params.get('learning_rate', 0.1),
                random_state=42,
                use_label_encoder=False,
                eval_metric='mlogloss',
            )
        elif model_type == 'logistic':
            return LogisticRegression(
                max_iter=params.get('max_iter', 1000),
                C=params.get('C', 1.0),
                random_state=42,
            )
        elif model_type == 'poisson':
            # Poisson uses a different approach — fall back to logistic for toolbox
            return LogisticRegression(max_iter=1000, random_state=42)
        elif model_type == 'elo':
            # Elo is not a sklearn model — fall back to logistic
            return LogisticRegression(max_iter=1000, random_state=42)
        elif model_type == 'neural_network':
            # Use sklearn MLPClassifier as a lightweight stand-in
            from sklearn.neural_network import MLPClassifier
            return MLPClassifier(
                hidden_layer_sizes=tuple(params.get('layers', [64, 32])),
                max_iter=params.get('max_iter', 200),
                random_state=42,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
