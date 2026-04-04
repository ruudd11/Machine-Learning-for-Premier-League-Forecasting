from django.contrib import admin
from .models import PipelineConfig, PipelineRun


@admin.register(PipelineConfig)
class PipelineConfigAdmin(admin.ModelAdmin):
    list_display = ('name', 'model_type', 'feature_set', 'user', 'created_at')
    list_filter = ('model_type', 'feature_set')


@admin.register(PipelineRun)
class PipelineRunAdmin(admin.ModelAdmin):
    list_display = ('pipeline', 'status', 'accuracy', 'total_predictions', 'created_at')
    list_filter = ('status',)
