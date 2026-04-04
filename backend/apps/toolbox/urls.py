from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import PipelineConfigViewSet, PipelineRunViewSet

router = DefaultRouter()
router.register(r'pipelines', PipelineConfigViewSet, basename='pipeline')
router.register(r'runs', PipelineRunViewSet, basename='pipeline-run')

urlpatterns = [
    path('', include(router.urls)),
]
