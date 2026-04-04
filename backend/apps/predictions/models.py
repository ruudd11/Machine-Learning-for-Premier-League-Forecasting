from django.db import models
from apps.core.models import Team, Season
from apps.matches.models import Match


class ModelType(models.Model):
    """A registered prediction model/pipeline."""
    name = models.CharField(max_length=100, unique=True)
    category = models.CharField(max_length=30, choices=[
        ('baseline', 'Baseline'),
        ('statistical', 'Statistical'),
        ('ml', 'Machine Learning'),
        ('deep_learning', 'Deep Learning'),
        ('ensemble', 'Ensemble'),
    ])
    description = models.TextField(blank=True)
    accuracy = models.FloatField(null=True, blank=True)
    is_active = models.BooleanField(default=True)
    last_trained = models.DateTimeField(null=True, blank=True)
    parameters = models.JSONField(default=dict, blank=True)

    def __str__(self):
        return f"{self.name} ({self.get_category_display()})"


class Prediction(models.Model):
    """A prediction for a specific match by a specific model."""
    match = models.ForeignKey(Match, on_delete=models.CASCADE, related_name='predictions')
    model_type = models.ForeignKey(ModelType, on_delete=models.CASCADE, related_name='predictions')
    predicted_result = models.CharField(max_length=1, choices=[
        ('H', 'Home Win'), ('D', 'Draw'), ('A', 'Away Win'),
    ])
    home_win_prob = models.FloatField()
    draw_prob = models.FloatField()
    away_win_prob = models.FloatField()
    predicted_home_goals = models.FloatField(null=True, blank=True)
    predicted_away_goals = models.FloatField(null=True, blank=True)
    confidence = models.FloatField(null=True, blank=True)
    is_correct = models.BooleanField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('match', 'model_type')
        ordering = ['-match__date']

    def __str__(self):
        return f"{self.model_type.name}: {self.match} -> {self.predicted_result}"


class ModelPerformance(models.Model):
    """Tracked performance metrics for each model over time."""
    model_type = models.ForeignKey(ModelType, on_delete=models.CASCADE, related_name='performance_records')
    season = models.ForeignKey(Season, on_delete=models.CASCADE)
    evaluated_at = models.DateTimeField(auto_now_add=True)
    total_predictions = models.IntegerField(default=0)
    correct_predictions = models.IntegerField(default=0)
    accuracy = models.FloatField(default=0.0)
    home_precision = models.FloatField(null=True, blank=True)
    draw_precision = models.FloatField(null=True, blank=True)
    away_precision = models.FloatField(null=True, blank=True)
    log_loss = models.FloatField(null=True, blank=True)
    brier_score = models.FloatField(null=True, blank=True)

    class Meta:
        ordering = ['-evaluated_at']

    def __str__(self):
        return f"{self.model_type.name} - {self.season}: {self.accuracy:.1%}"


class EloRating(models.Model):
    """Elo rating snapshot for a team after each match."""
    team = models.ForeignKey(Team, on_delete=models.CASCADE, related_name='elo_history')
    match = models.ForeignKey(Match, on_delete=models.CASCADE, related_name='elo_snapshots')
    rating = models.FloatField()
    rating_change = models.FloatField(default=0.0)
    recorded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-match__date']
        unique_together = ('team', 'match')

    def __str__(self):
        return f"{self.team.name}: {self.rating:.0f} after {self.match}"
