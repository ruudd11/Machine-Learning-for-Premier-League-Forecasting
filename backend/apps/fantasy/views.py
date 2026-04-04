from rest_framework import viewsets
from .models import FPLPlayer
from .serializers import FPLPlayerSerializer


class FPLPlayerViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = FPLPlayer.objects.all()
    serializer_class = FPLPlayerSerializer
    filterset_fields = ['position', 'team_short']
    search_fields = ['web_name', 'first_name', 'second_name']
    ordering_fields = [
        'total_points', 'form', 'price', 'minutes',
        'expected_goals', 'expected_assists', 'ict_index',
        'defensive_contribution', 'fdr_avg',
    ]
