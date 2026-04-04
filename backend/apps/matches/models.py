from django.db import models
from apps.core.models import Team, Season


class Match(models.Model):
    RESULT_CHOICES = [('H', 'Home Win'), ('D', 'Draw'), ('A', 'Away Win')]

    season = models.ForeignKey(Season, on_delete=models.CASCADE, related_name='matches')
    game_id = models.CharField(max_length=50, unique=True, blank=True, null=True)
    date = models.DateTimeField()
    week = models.IntegerField(null=True, blank=True)
    day = models.CharField(max_length=5, blank=True)
    home_team = models.ForeignKey(Team, on_delete=models.CASCADE, related_name='home_matches')
    away_team = models.ForeignKey(Team, on_delete=models.CASCADE, related_name='away_matches')
    home_goals = models.IntegerField(null=True, blank=True)
    away_goals = models.IntegerField(null=True, blank=True)
    result = models.CharField(max_length=1, choices=RESULT_CHOICES, blank=True)
    home_xg = models.FloatField(null=True, blank=True)
    away_xg = models.FloatField(null=True, blank=True)
    home_formation = models.CharField(max_length=20, blank=True)
    away_formation = models.CharField(max_length=20, blank=True)
    attendance = models.IntegerField(null=True, blank=True)
    venue = models.CharField(max_length=100, blank=True)
    referee = models.CharField(max_length=100, blank=True)

    class Meta:
        ordering = ['-date']
        verbose_name_plural = 'matches'

    def __str__(self):
        return f"{self.home_team} vs {self.away_team} ({self.date:%Y-%m-%d})"


class MatchStats(models.Model):
    """Extended match statistics from MatchHistory data."""
    match = models.OneToOneField(Match, on_delete=models.CASCADE, related_name='stats')
    # Half-time
    ht_home_goals = models.IntegerField(null=True, blank=True)
    ht_away_goals = models.IntegerField(null=True, blank=True)
    ht_result = models.CharField(max_length=1, blank=True)
    # Shots
    home_shots = models.IntegerField(null=True, blank=True)
    away_shots = models.IntegerField(null=True, blank=True)
    home_shots_on_target = models.IntegerField(null=True, blank=True)
    away_shots_on_target = models.IntegerField(null=True, blank=True)
    # Fouls / cards
    home_fouls = models.IntegerField(null=True, blank=True)
    away_fouls = models.IntegerField(null=True, blank=True)
    home_corners = models.IntegerField(null=True, blank=True)
    away_corners = models.IntegerField(null=True, blank=True)
    home_yellows = models.IntegerField(null=True, blank=True)
    away_yellows = models.IntegerField(null=True, blank=True)
    home_reds = models.IntegerField(null=True, blank=True)
    away_reds = models.IntegerField(null=True, blank=True)

    class Meta:
        verbose_name_plural = 'match stats'

    def __str__(self):
        return f"Stats for {self.match}"


class MatchOdds(models.Model):
    """Betting odds from MatchHistory data."""
    match = models.OneToOneField(Match, on_delete=models.CASCADE, related_name='odds')
    b365_home = models.FloatField(null=True, blank=True)
    b365_draw = models.FloatField(null=True, blank=True)
    b365_away = models.FloatField(null=True, blank=True)
    avg_home = models.FloatField(null=True, blank=True)
    avg_draw = models.FloatField(null=True, blank=True)
    avg_away = models.FloatField(null=True, blank=True)
    max_home = models.FloatField(null=True, blank=True)
    max_draw = models.FloatField(null=True, blank=True)
    max_away = models.FloatField(null=True, blank=True)
    b365_over_25 = models.FloatField(null=True, blank=True)
    b365_under_25 = models.FloatField(null=True, blank=True)

    class Meta:
        verbose_name_plural = 'match odds'

    def __str__(self):
        return f"Odds for {self.match}"


class TeamSeasonStats(models.Model):
    """Aggregated team stats per season (from team CSVs)."""
    team = models.ForeignKey(Team, on_delete=models.CASCADE, related_name='season_stats')
    season = models.ForeignKey(Season, on_delete=models.CASCADE, related_name='team_stats')
    # Shooting
    goals = models.IntegerField(default=0)
    shots = models.IntegerField(default=0)
    shots_on_target = models.IntegerField(default=0)
    xg = models.FloatField(default=0.0)
    npxg = models.FloatField(default=0.0)
    # Passing
    passes_completed = models.IntegerField(default=0)
    passes_attempted = models.IntegerField(default=0)
    pass_completion_pct = models.FloatField(default=0.0)
    # Possession
    possession = models.FloatField(default=0.0)
    touches = models.IntegerField(default=0)
    # Misc
    fouls_committed = models.IntegerField(default=0)
    yellow_cards = models.IntegerField(default=0)
    red_cards = models.IntegerField(default=0)

    class Meta:
        unique_together = ('team', 'season')
        ordering = ['-season__start_year', 'team__name']

    def __str__(self):
        return f"{self.team} - {self.season}"
