from celery import shared_task
from django.utils import timezone


@shared_task(bind=True, max_retries=0)
def execute_pipeline(self, run_id):
    """Execute a user-configured ML pipeline."""
    from .models import PipelineRun
    from apps.predictions.services.pipeline_runner import PipelineRunner

    run = PipelineRun.objects.select_related('pipeline').get(id=run_id)
    run.status = 'running'
    run.started_at = timezone.now()
    run.save(update_fields=['status', 'started_at'])

    try:
        runner = PipelineRunner(run.pipeline)
        results = runner.execute()

        run.status = 'completed'
        run.accuracy = results['accuracy']
        run.total_predictions = results['total_predictions']
        run.precision_home = results.get('precision_home')
        run.precision_draw = results.get('precision_draw')
        run.precision_away = results.get('precision_away')
        run.log_loss = results.get('log_loss')
        run.confusion_matrix = results.get('confusion_matrix', {})
        run.feature_importance = results.get('feature_importance', {})
        run.completed_at = timezone.now()
        run.save()

    except Exception as exc:
        run.status = 'failed'
        run.error_message = str(exc)
        run.completed_at = timezone.now()
        run.save(update_fields=['status', 'error_message', 'completed_at'])
        raise
