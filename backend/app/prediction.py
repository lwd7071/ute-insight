"""G1 HTTP adapter over the shared Validation-only registry and inference core."""
from pathlib import Path
from uuid import uuid4

from ml.inference import InferenceCore, InferenceError
from ml.inference.core import agreement
from .corpus import safe_text
from ml.registry import ModelRegistry


class PredictionService:
    def __init__(self, root: Path, dataset_version: str, *, registry=None):
        self.registry = registry if registry is not None else ModelRegistry(root)
        if self.registry.protocol['dataset_version'] != dataset_version:
            raise ValueError('Prediction corpus version mismatch')
        self.core = InferenceCore(self.registry)

    @staticmethod
    def error(model, task, code, message):
        return {'model_id': model, 'task_id': task, 'code': code, 'message': message}

    def predict_payload(self, req):
        """Translate existing HTTP request semantics without training or loading files directly."""
        out = {'request_id': uuid4().hex, 'entity_type': req.entity_type, 'predictions': [], 'errors': []}
        models = list(dict.fromkeys(req.model_ids))
        # The V5 core applies the pinned public projection itself, as during training.
        project = (lambda text: text) if self.registry.public_provenance else safe_text
        for task in dict.fromkeys(req.task_ids):
            if self.registry.tasks[task]['entity'] != req.entity_type:
                for model in models:
                    out['predictions'].append({'model_id': model, 'task_id': task, 'status': 'error'})
                    out['errors'].append(self.error(model, task, 'entity_task_mismatch', 'Task does not apply to entity.'))
                continue
            options = dict(model_ids=models, task_ids=[task],
                           selection='best_per_task' if req.selection == 'best' else 'compare',
                           include_explanation=req.include_explanation)
            try:
                result = (self.core.predict_post(project(req.text), **options) if req.entity_type == 'post' else
                          self.core.predict_comment(project(req.text), post_text=project(req.parent_text) if req.parent_text is not None else None, **options))
            except InferenceError as exc:
                for model in models:
                    out['predictions'].append({'model_id': model, 'task_id': task, 'status': 'error'})
                    out['errors'].append(self.error(model, task, exc.code, 'Input cannot be processed.'))
                continue
            for item in result['predictions']:
                p = dict(item)
                code = p['status']
                if code != 'ok':
                    unavailable = code in {'model_unavailable', 'context_required'}
                    p['status'] = 'unavailable' if unavailable else 'error'
                    api_code = 'artifact_unavailable' if code == 'model_unavailable' else code if unavailable else 'inference_failed'
                    out['errors'].append(self.error(p['model_id'], task, api_code, 'Selected Validation prediction unavailable.'))
                out['predictions'].append(p)
        out["agreement_by_task"] = agreement(out["predictions"])
        out["dataset_version"] = self.registry.protocol["dataset_version"]
        return out

    def predict(self, req):
        from .schemas import PredictResponse
        return PredictResponse(**self.predict_payload(req))
