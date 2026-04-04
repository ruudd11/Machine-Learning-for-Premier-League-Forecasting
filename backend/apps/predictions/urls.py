from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import ModelTypeViewSet, PredictionViewSet, ModelPerformanceViewSet, EloRatingViewSet

router = DefaultRouter()
router.register(r'models', ModelTypeViewSet, basename='model-type')
router.register(r'', PredictionViewSet, basename='prediction')
router.register(r'performance', ModelPerformanceViewSet, basename='model-performance')
router.register(r'elo', EloRatingViewSet, basename='elo-rating')

urlpatterns = [
    path('', include(router.urls)),
]
