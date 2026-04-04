from rest_framework import serializers
from .models import PipelineConfig, PipelineRun


class PipelineConfigSerializer(serializers.ModelSerializer):
    class Meta:
        model = PipelineConfig
        fields = '__all__'
        read_only_fields = ['user', 'created_at', 'updated_at']


class PipelineRunSerializer(serializers.ModelSerializer):
    pipeline_name = serializers.CharField(source='pipeline.name', read_only=True)

    class Meta:
        model = PipelineRun
        fields = '__all__'
        read_only_fields = [
            'status', 'accuracy', 'precision_home', 'precision_draw', 'precision_away',
            'total_predictions', 'log_loss', 'confusion_matrix', 'feature_importance',
            'error_message', 'celery_task_id', 'started_at', 'completed_at', 'created_at',
        ]
