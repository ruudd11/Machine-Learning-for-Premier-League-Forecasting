from django.contrib import admin
from .models import Match, MatchStats, MatchOdds, TeamSeasonStats


@admin.register(Match)
class MatchAdmin(admin.ModelAdmin):
    list_display = ('date', 'home_team', 'away_team', 'home_goals', 'away_goals', 'result', 'season')
    list_filter = ('season', 'result')
    search_fields = ('home_team__name', 'away_team__name')
    date_hierarchy = 'date'


@admin.register(MatchStats)
class MatchStatsAdmin(admin.ModelAdmin):
    list_display = ('match', 'home_shots', 'away_shots', 'home_shots_on_target', 'away_shots_on_target')


@admin.register(MatchOdds)
class MatchOddsAdmin(admin.ModelAdmin):
    list_display = ('match', 'b365_home', 'b365_draw', 'b365_away')


@admin.register(TeamSeasonStats)
class TeamSeasonStatsAdmin(admin.ModelAdmin):
    list_display = ('team', 'season', 'goals', 'xg', 'possession')
    list_filter = ('season',)
