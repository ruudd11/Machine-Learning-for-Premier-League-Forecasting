from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import TeamViewSet, SeasonViewSet

router = DefaultRouter()
router.register(r'teams', TeamViewSet)
router.register(r'seasons', SeasonViewSet)

urlpatterns = [
    path('', include(router.urls)),
]
