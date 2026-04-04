from rest_framework import serializers
from .models import Match, MatchStats, MatchOdds, TeamSeasonStats
from apps.core.serializers import TeamSerializer


class MatchStatsSerializer(serializers.ModelSerializer):
    class Meta:
        model = MatchStats
        exclude = ['id', 'match']


class MatchOddsSerializer(serializers.ModelSerializer):
    class Meta:
        model = MatchOdds
        exclude = ['id', 'match']


class MatchListSerializer(serializers.ModelSerializer):
    home_team_name = serializers.CharField(source='home_team.name', read_only=True)
    away_team_name = serializers.CharField(source='away_team.name', read_only=True)
    season_code = serializers.CharField(source='season.code', read_only=True)

    class Meta:
        model = Match
        fields = [
            'id', 'game_id', 'date', 'week', 'day',
            'home_team', 'home_team_name', 'away_team', 'away_team_name',
            'home_goals', 'away_goals', 'result',
            'home_xg', 'away_xg',
            'home_formation', 'away_formation',
            'attendance', 'venue', 'referee',
            'season_code',
        ]


class MatchDetailSerializer(serializers.ModelSerializer):
    home_team = TeamSerializer(read_only=True)
    away_team = TeamSerializer(read_only=True)
    stats = MatchStatsSerializer(read_only=True)
    odds = MatchOddsSerializer(read_only=True)

    class Meta:
        model = Match
        fields = '__all__'


class TeamSeasonStatsSerializer(serializers.ModelSerializer):
    team_name = serializers.CharField(source='team.name', read_only=True)
    season_code = serializers.CharField(source='season.code', read_only=True)

    class Meta:
        model = TeamSeasonStats
        fields = '__all__'
