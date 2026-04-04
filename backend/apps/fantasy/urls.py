from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import FPLPlayerViewSet

router = DefaultRouter()
router.register(r'players', FPLPlayerViewSet, basename='fpl-player')

urlpatterns = [
    path('', include(router.urls)),
]
