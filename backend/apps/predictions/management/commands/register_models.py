"""
Management command to register pipeline results into the Django database.
Loads results from JSON files produced by pipeline_builder scripts.
"""

import json
from pathlib import Path
from django.core.management.base import BaseCommand
from django.utils import timezone
from apps.predictions.models import ModelType


DATA_DIR = Path("/data")


class Command(BaseCommand):
    help = "Register prediction pipeline results as ModelType records"

    def handle(self, *args, **options):
        models_to_register = []

        # --- Existing baseline results ---
        baseline_file = DATA_DIR / "baseline_results.json"
        if baseline_file.exists():
            with open(baseline_file) as f:
                data = json.load(f)
            for name, metrics in data.items():
                if isinstance(metrics, dict) and "accuracy" in metrics:
                    models_to_register.append({
                        "name": f"Baseline: {name}",
                        "category": "baseline",
                        "accuracy": metrics["accuracy"],
                        "description": f"Baseline model: {name}",
                        "parameters": metrics,
                    })

        # --- Statistical model results ---
        stat_file = DATA_DIR / "statistical_model_results.json"
        if stat_file.exists():
            with open(stat_file) as f:
                data = json.load(f)
            for name, metrics in data.items():
                if isinstance(metrics, dict) and "accuracy" in metrics:
                    models_to_register.append({
                        "name": f"Statistical: {name}",
                        "category": "statistical",
                        "accuracy": metrics["accuracy"],
                        "description": f"Statistical model: {name}",
                        "parameters": metrics,
                    })

        # --- ML model results ---
        ml_file = DATA_DIR / "ml_model_results.json"
        if ml_file.exists():
            with open(ml_file) as f:
                data = json.load(f)
            for name, metrics in data.items():
                if isinstance(metrics, dict) and "accuracy" in metrics:
                    models_to_register.append({
                        "name": f"ML: {name}",
                        "category": "ml",
                        "accuracy": metrics["accuracy"],
                        "description": f"ML model: {name}",
                        "parameters": metrics,
                    })

        # --- Deep learning results ---
        dl_file = DATA_DIR / "deep_learning_results.json"
        if dl_file.exists():
            with open(dl_file) as f:
                data = json.load(f)
            if isinstance(data, dict) and "accuracy" in data:
                models_to_register.append({
                    "name": "Deep Learning: Neural Network",
                    "category": "deep_learning",
                    "accuracy": data["accuracy"],
                    "description": "Deep learning neural network model",
                    "parameters": {k: v for k, v in data.items() if k != "accuracy"},
                })

        # --- Pipeline builder v1 results ---
        v1_file = DATA_DIR / "pipeline_builder_results.json"
        if v1_file.exists():
            with open(v1_file) as f:
                data = json.load(f)
            for name, metrics in data.get("pipeline_results", {}).items():
                if isinstance(metrics, dict) and "accuracy" in metrics:
                    cat = "ensemble" if "Stack" in name or "Vote" in name or "Ens" in name else "ml"
                    models_to_register.append({
                        "name": f"Pipeline v1: {name}",
                        "category": cat,
                        "accuracy": metrics["accuracy"],
                        "description": f"Pipeline Builder v1 — {name}",
                        "parameters": metrics,
                    })

        # --- Pipeline builder v3 results (best models) ---
        v3_file = DATA_DIR / "pipeline_v3_results.json"
        if v3_file.exists():
            with open(v3_file) as f:
                data = json.load(f)
            for name, metrics in data.get("v3_results", {}).items():
                if isinstance(metrics, dict):
                    acc = metrics.get("accuracy_with_thresh", metrics.get("accuracy"))
                    if acc and acc >= 0.50:
                        cat = "ensemble" if "Ensemble" in name or "Hybrid" in name else "ml"
                        models_to_register.append({
                            "name": f"Pipeline v3: {name}",
                            "category": cat,
                            "accuracy": acc,
                            "description": f"Pipeline Builder v3 (MI feature selection + threshold tuning) — {name}",
                            "parameters": metrics,
                        })

        # Register all models
        created = 0
        updated = 0
        for m in models_to_register:
            obj, was_created = ModelType.objects.update_or_create(
                name=m["name"],
                defaults={
                    "category": m["category"],
                    "accuracy": m["accuracy"],
                    "description": m["description"],
                    "parameters": m["parameters"],
                    "last_trained": timezone.now(),
                    "is_active": True,
                },
            )
            if was_created:
                created += 1
            else:
                updated += 1

        self.stdout.write(self.style.SUCCESS(
            f"Done: {created} created, {updated} updated, {created + updated} total models registered"
        ))

        # Show top models
        top = ModelType.objects.order_by("-accuracy")[:10]
        self.stdout.write("\nTop 10 models by accuracy:")
        for m in top:
            marker = " ✓ >55%" if m.accuracy and m.accuracy >= 0.55 else ""
            self.stdout.write(f"  {m.accuracy:.4f}  {m.name}{marker}")
