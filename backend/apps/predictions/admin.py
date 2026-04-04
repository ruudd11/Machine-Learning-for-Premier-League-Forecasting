from django.contrib import admin
from .models import ModelType, Prediction, ModelPerformance, EloRating


@admin.register(ModelType)
class ModelTypeAdmin(admin.ModelAdmin):
    list_display = ('name', 'category', 'accuracy', 'is_active', 'last_trained')
    list_filter = ('category', 'is_active')


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('match', 'model_type', 'predicted_result', 'confidence', 'is_correct')
    list_filter = ('model_type', 'predicted_result', 'is_correct')


@admin.register(ModelPerformance)
class ModelPerformanceAdmin(admin.ModelAdmin):
    list_display = ('model_type', 'season', 'accuracy', 'total_predictions')
    list_filter = ('model_type', 'season')


@admin.register(EloRating)
class EloRatingAdmin(admin.ModelAdmin):
    list_display = ('team', 'rating', 'rating_change', 'match')
    list_filter = ('team',)
