from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import MatchViewSet, TeamSeasonStatsViewSet

router = DefaultRouter()
router.register(r'', MatchViewSet, basename='match')
router.register(r'team-stats', TeamSeasonStatsViewSet, basename='team-season-stats')

urlpatterns = [
    path('', include(router.urls)),
]
