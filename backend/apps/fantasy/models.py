from django.db import models


class FPLPlayer(models.Model):
    """Player data from the official FPL API with calculated points."""
    POSITION_CHOICES = [
        ('GK', 'Goalkeeper'), ('DEF', 'Defender'),
        ('MID', 'Midfielder'), ('FWD', 'Forward'),
    ]

    fpl_id = models.IntegerField(unique=True)
    web_name = models.CharField(max_length=100)
    first_name = models.CharField(max_length=100, blank=True)
    second_name = models.CharField(max_length=100, blank=True)
    team_name = models.CharField(max_length=100)
    team_short = models.CharField(max_length=5)
    position = models.CharField(max_length=3, choices=POSITION_CHOICES)
    price = models.FloatField(default=0.0)

    # Points
    total_points = models.IntegerField(default=0)
    calculated_points = models.IntegerField(default=0)
    points_per_game = models.FloatField(default=0.0)
    form = models.FloatField(default=0.0)
    bonus = models.IntegerField(default=0)
    value_season = models.FloatField(default=0.0)
    value_form = models.FloatField(default=0.0)

    # Core stats
    minutes = models.IntegerField(default=0)
    starts = models.IntegerField(default=0)
    goals_scored = models.IntegerField(default=0)
    assists = models.IntegerField(default=0)
    clean_sheets = models.IntegerField(default=0)
    goals_conceded = models.IntegerField(default=0)
    own_goals = models.IntegerField(default=0)
    penalties_saved = models.IntegerField(default=0)
    penalties_missed = models.IntegerField(default=0)
    yellow_cards = models.IntegerField(default=0)
    red_cards = models.IntegerField(default=0)
    saves = models.IntegerField(default=0)
    defensive_contribution = models.IntegerField(default=0)

    # Expected stats
    expected_goals = models.FloatField(default=0.0)
    expected_assists = models.FloatField(default=0.0)
    expected_goal_involvements = models.FloatField(default=0.0)
    expected_goals_conceded = models.FloatField(default=0.0)

    # ICT index
    influence = models.FloatField(default=0.0)
    creativity = models.FloatField(default=0.0)
    threat = models.FloatField(default=0.0)
    ict_index = models.FloatField(default=0.0)

    # Per 90 stats
    xg_per_90 = models.FloatField(default=0.0)
    xa_per_90 = models.FloatField(default=0.0)
    xgi_per_90 = models.FloatField(default=0.0)
    goals_conceded_per_90 = models.FloatField(default=0.0)
    clean_sheets_per_90 = models.FloatField(default=0.0)
    saves_per_90 = models.FloatField(default=0.0)
    dc_per_90 = models.FloatField(default=0.0)

    # FDR & ownership
    fdr_avg = models.FloatField(default=0.0)
    fdr_next5 = models.JSONField(default=list)
    selected_by_percent = models.FloatField(default=0.0)
    transfers_in = models.IntegerField(default=0)
    transfers_out = models.IntegerField(default=0)

    # Availability
    chance_of_playing = models.IntegerField(null=True, blank=True)
    news = models.TextField(blank=True)

    # Meta
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-total_points']

    def __str__(self):
        return f"{self.web_name} ({self.team_short}) - {self.total_points}pts"
