from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response
from .models import PipelineConfig, PipelineRun
from .serializers import PipelineConfigSerializer, PipelineRunSerializer


class PipelineConfigViewSet(viewsets.ModelViewSet):
    serializer_class = PipelineConfigSerializer

    def get_queryset(self):
        if self.request.user.is_authenticated:
            return PipelineConfig.objects.filter(user=self.request.user)
        # Allow anonymous access for demo purposes
        return PipelineConfig.objects.filter(user__isnull=True)

    def perform_create(self, serializer):
        user = self.request.user if self.request.user.is_authenticated else None
        serializer.save(user=user)

    @action(detail=True, methods=['post'])
    def run(self, request, pk=None):
        """Trigger a pipeline run via Celery."""
        pipeline = self.get_object()

        # Create the run record
        run = PipelineRun.objects.create(pipeline=pipeline, status='pending')

        # Dispatch to Celery
        from .tasks import execute_pipeline
        task = execute_pipeline.delay(run.id)
        run.celery_task_id = task.id
        run.save(update_fields=['celery_task_id'])

        return Response(
            PipelineRunSerializer(run).data,
            status=status.HTTP_202_ACCEPTED,
        )


class PipelineRunViewSet(viewsets.ReadOnlyModelViewSet):
    serializer_class = PipelineRunSerializer
    filterset_fields = ['pipeline', 'status']

    def get_queryset(self):
        if self.request.user.is_authenticated:
            return PipelineRun.objects.filter(pipeline__user=self.request.user)
        return PipelineRun.objects.filter(pipeline__user__isnull=True)
