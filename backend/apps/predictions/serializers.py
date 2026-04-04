from rest_framework import serializers
from .models import ModelType, Prediction, ModelPerformance, EloRating


class ModelTypeSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelType
        fields = '__all__'


class PredictionSerializer(serializers.ModelSerializer):
    model_name = serializers.CharField(source='model_type.name', read_only=True)
    home_team = serializers.CharField(source='match.home_team.name', read_only=True)
    away_team = serializers.CharField(source='match.away_team.name', read_only=True)
    match_date = serializers.DateTimeField(source='match.date', read_only=True)
    actual_result = serializers.CharField(source='match.result', read_only=True)

    class Meta:
        model = Prediction
        fields = [
            'id', 'match', 'model_type', 'model_name',
            'home_team', 'away_team', 'match_date',
            'predicted_result', 'actual_result',
            'home_win_prob', 'draw_prob', 'away_win_prob',
            'predicted_home_goals', 'predicted_away_goals',
            'confidence', 'is_correct', 'created_at',
        ]


class ModelPerformanceSerializer(serializers.ModelSerializer):
    model_name = serializers.CharField(source='model_type.name', read_only=True)
    model_category = serializers.CharField(source='model_type.category', read_only=True)
    season_code = serializers.CharField(source='season.code', read_only=True)

    class Meta:
        model = ModelPerformance
        fields = '__all__'


class EloRatingSerializer(serializers.ModelSerializer):
    team_name = serializers.CharField(source='team.name', read_only=True)

    class Meta:
        model = EloRating
        fields = ['id', 'team', 'team_name', 'rating', 'rating_change', 'match', 'recorded_at']
