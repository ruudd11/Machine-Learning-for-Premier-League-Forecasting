from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response
from .models import ModelType, Prediction, ModelPerformance, EloRating
from .serializers import (
    ModelTypeSerializer, PredictionSerializer,
    ModelPerformanceSerializer, EloRatingSerializer,
)


class ModelTypeViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = ModelType.objects.all()
    serializer_class = ModelTypeSerializer

    @action(detail=False, methods=['get'])
    def comparison(self, request):
        """Return all models with their latest accuracy for comparison chart."""
        models = ModelType.objects.filter(is_active=True).order_by('category', 'name')
        data = ModelTypeSerializer(models, many=True).data
        return Response(data)


class PredictionViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Prediction.objects.select_related('match', 'model_type', 'match__home_team', 'match__away_team')
    serializer_class = PredictionSerializer
    filterset_fields = ['model_type', 'predicted_result', 'is_correct', 'match__season__code']
    ordering_fields = ['match__date', 'confidence']
    ordering = ['-match__date']

    @action(detail=False, methods=['get'])
    def upcoming(self, request):
        """Return predictions for matches that haven't been played yet."""
        preds = self.get_queryset().filter(match__result='')
        serializer = self.get_serializer(preds, many=True)
        return Response(serializer.data)


class ModelPerformanceViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = ModelPerformance.objects.select_related('model_type', 'season')
    serializer_class = ModelPerformanceSerializer
    filterset_fields = ['model_type', 'season__code']


class EloRatingViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = EloRating.objects.select_related('team', 'match')
    serializer_class = EloRatingSerializer
    filterset_fields = ['team']
    ordering = ['-match__date']

    @action(detail=False, methods=['get'])
    def current(self, request):
        """Get latest Elo rating for each team."""
        from django.db.models import Max, Subquery, OuterRef
        from apps.core.models import Team

        latest_per_team = (
            EloRating.objects
            .filter(team=OuterRef('pk'))
            .order_by('-match__date')
            .values('rating')[:1]
        )
        teams = Team.objects.annotate(
            current_elo=Subquery(latest_per_team)
        ).filter(current_elo__isnull=False).order_by('-current_elo')

        data = [{'team': t.name, 'elo_rating': t.current_elo} for t in teams]
        return Response(data)
