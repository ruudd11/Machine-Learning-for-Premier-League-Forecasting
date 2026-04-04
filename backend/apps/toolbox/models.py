from django.db import models
from django.contrib.auth.models import User


class PipelineConfig(models.Model):
    """User-created pipeline configuration for the toolbox."""
    MODEL_CHOICES = [
        ('poisson', 'Poisson Regression'),
        ('elo', 'Elo Rating'),
        ('logistic', 'Logistic Regression'),
        ('random_forest', 'Random Forest'),
        ('xgboost', 'XGBoost'),
        ('gradient_boosting', 'Gradient Boosting'),
        ('neural_network', 'Neural Network'),
        ('bayesian', 'Bayesian Model'),
        ('ensemble', 'Ensemble / Stacking'),
        ('market_residual', 'Market-Residual'),
        ('dynamic_strength', 'Dynamic Strength'),
    ]
    FEATURE_SET_CHOICES = [
        ('basic', 'Basic (form, goals)'),
        ('standard', 'Standard (+ xG, h2h)'),
        ('advanced', 'Advanced (+ formations, possession, shots)'),
        ('full', 'Full (all available features)'),
    ]
    TARGET_CHOICES = [
        ('match_result', 'Match Result (H/D/A)'),
        ('over_under', 'Over/Under Goals'),
        ('btts', 'Both Teams to Score'),
        ('exact_score', 'Exact Score'),
        ('next_goal', 'Team to Score Next'),
        ('player_props', 'Player Props'),
        ('table_projection', 'League Table Projection'),
        ('relegation_title', 'Relegation / Title Probabilities'),
    ]
    RECIPE_CHOICES = [
        ('custom', 'Custom'),
        ('simple_form', 'Simple Form Model'),
        ('xg_based', 'xG-Based Model'),
        ('elo_context', 'Elo + Context'),
        ('market_residual', 'Market-Residual Model'),
        ('squad_availability', 'Squad Availability Model'),
        ('tactical_matchup', 'Tactical Matchup Model'),
        ('low_data', 'Low-Data Model'),
        ('sparse_data', 'Women\'s Football Sparse-Data Model'),
        ('advanced_template', 'Custom Advanced Template'),
    ]
    CALIBRATION_CHOICES = [
        ('none', 'No Calibration'),
        ('isotonic', 'Isotonic Regression'),
        ('platt', 'Platt Scaling'),
        ('beta', 'Beta Calibration'),
        ('temperature', 'Temperature Scaling'),
        ('auto', 'Auto-Select Best'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='pipelines', null=True, blank=True)
    name = models.CharField(max_length=100)
    description = models.TextField(blank=True)
    prediction_target = models.CharField(max_length=30, choices=TARGET_CHOICES, default='match_result')
    model_type = models.CharField(max_length=30, choices=MODEL_CHOICES)
    feature_set = models.CharField(max_length=20, choices=FEATURE_SET_CHOICES, default='standard')
    feature_recipe = models.CharField(max_length=30, choices=RECIPE_CHOICES, default='custom')
    calibration = models.CharField(max_length=20, choices=CALIBRATION_CHOICES, default='none')
    parameters = models.JSONField(default=dict, blank=True, help_text="Model hyperparameters")
    data_sources = models.JSONField(default=dict, blank=True, help_text="Data source toggles")
    features_config = models.JSONField(default=dict, blank=True, help_text="Feature builder config")
    training_config = models.JSONField(default=dict, blank=True, help_text="Training setup config")
    ensemble_config = models.JSONField(default=dict, blank=True, help_text="Ensemble designer config")
    scenario_config = models.JSONField(default=dict, blank=True, help_text="Scenario overrides")
    test_ratio = models.FloatField(default=0.2)
    is_published = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.name} ({self.get_model_type_display()})"


class PipelineRun(models.Model):
    """Result of running a user pipeline."""
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('running', 'Running'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]

    pipeline = models.ForeignKey(PipelineConfig, on_delete=models.CASCADE, related_name='runs')
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    accuracy = models.FloatField(null=True, blank=True)
    precision_home = models.FloatField(null=True, blank=True)
    precision_draw = models.FloatField(null=True, blank=True)
    precision_away = models.FloatField(null=True, blank=True)
    total_predictions = models.IntegerField(default=0)
    log_loss = models.FloatField(null=True, blank=True)
    confusion_matrix = models.JSONField(default=dict, blank=True)
    feature_importance = models.JSONField(default=dict, blank=True)
    error_message = models.TextField(blank=True)
    celery_task_id = models.CharField(max_length=255, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.pipeline.name} run ({self.status}) - {self.accuracy or 'N/A'}"
