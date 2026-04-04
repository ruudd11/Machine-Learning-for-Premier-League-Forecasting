from rest_framework import viewsets
from .models import Match, TeamSeasonStats
from .serializers import MatchListSerializer, MatchDetailSerializer, TeamSeasonStatsSerializer


class MatchViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Match.objects.select_related('home_team', 'away_team', 'season')
    filterset_fields = ['season__code', 'home_team', 'away_team', 'result', 'week']
    search_fields = ['home_team__name', 'away_team__name', 'venue', 'referee']
    ordering_fields = ['date', 'week', 'home_goals', 'away_goals']
    ordering = ['-date']

    def get_serializer_class(self):
        if self.action == 'retrieve':
            return MatchDetailSerializer
        return MatchListSerializer


class TeamSeasonStatsViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = TeamSeasonStats.objects.select_related('team', 'season')
    serializer_class = TeamSeasonStatsSerializer
    filterset_fields = ['team', 'season__code']
