"""
URL configuration for FootballAI project.
"""

from django.contrib import admin
from django.urls import path, include
from apps.core.frontend_views import home, data_view, team_detail_view, team_compare_view, pipelines_view, pipeline_detail_view, fantasy_view, toolbox_view, pipeline_simulate, toolbox_save, toolbox_load, quick_predict

urlpatterns = [
    path('', home, name='home'),
    path('data/', data_view, name='data'),
    path('data/team/<int:team_id>/', team_detail_view, name='team_detail'),
    path('data/compare/', team_compare_view, name='team_compare'),
    path('pipelines/', pipelines_view, name='pipelines'),
    path('pipelines/simulate/', pipeline_simulate, name='pipeline_simulate'),
    path('pipelines/<slug:slug>/', pipeline_detail_view, name='pipeline_detail'),
    path('fantasy/', fantasy_view, name='fantasy'),
    path('toolbox/', toolbox_view, name='toolbox'),
    path('toolbox/save/', toolbox_save, name='toolbox_save'),
    path('toolbox/load/', toolbox_load, name='toolbox_load'),
    path('toolbox/quick-predict/', quick_predict, name='toolbox_quick_predict'),
    path('admin/', admin.site.urls),
    path('api/', include('apps.core.urls')),
    path('api/matches/', include('apps.matches.urls')),
    path('api/predictions/', include('apps.predictions.urls')),
    path('api/fantasy/', include('apps.fantasy.urls')),
    path('api/toolbox/', include('apps.toolbox.urls')),
]
