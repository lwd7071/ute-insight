"""Trusted local paired V6 inference; no fitting and no held-out corpus access."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.preprocessing import normalize as l2_normalize

from ml.inference.core import agreement, validate_text
from ml.preprocessing.text import load_dictionary, normalize
from .manual_comparison import load_comparison

MODELS = ("naive_bayes", "knn", "logistic_regression", "svm", "decision_tree", "random_forest")
TASKS = ("post_topic", "post_sentiment", "post_spam", "comment_role", "comment_sentiment", "comment_spam")
ARMS = ("library", "manual")
OWNERS = dict(zip(MODELS, ("A", "A", "B", "B", "C", "C"), strict=True))
DATASET = "v6-bc07ac9143f6"
IDENTITY = dict(
    dataset_version=DATASET,
    release_sha256="bc07ac9143f69e1e38f939ec7a2b64a04d2d4c9ca7c0c39a809aefa63b905fe6",
    registry_profile="v6_paired",
    split_version="26a4298ff5d9dcaab306e4cf5b6b172fed1a1fcaf116b649415b82a85a553c7c",
    cv_version="not_used_fixed_hyperparameters",
    test_locked=True,
)


def canonical_sha(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


class ArtifactUnavailable(ValueError):
    pass


def artifact_key(task, model, implementation):
    if task not in TASKS or model not in MODELS or implementation not in ARMS:
        raise ArtifactUnavailable("Unknown paired model")
    return "/".join((task, model, implementation))


class PairedInference:
    def __init__(self, root: Path, artifact_root: Path | None):
        self.root = Path(root)
        # Server-owned absolute path only; no client can select its own archive/file.
        self.artifact_root = Path(artifact_root).resolve() if artifact_root and Path(artifact_root).is_absolute() else None

    @lru_cache(maxsize=1)
    def _metadata(self):
        try:
            folder = self.root / "reports/team_v6_manual"
            report = json.loads((folder / "results.json").read_text(encoding="utf-8-sig"))
            manifest = json.loads((folder / "artifact_checksums.json").read_text(encoding="utf-8-sig"))
            dictionary = load_dictionary(self.root / "configs/teencode.json")
            pins = manifest["pipelines"]
            expected = {artifact_key(t, m, i) for t in TASKS for m in MODELS for i in ARMS}
            if (report["version"] != DATASET or manifest["version"] != DATASET
                    or manifest["report_sha256"] != canonical_sha(report)
                    or manifest["dictionary_sha256"] != canonical_sha(dictionary)
                    or set(pins) != expected
                    or any(not isinstance(x, str) or len(x) != 64 or any(c not in "0123456789abcdef" for c in x) for x in pins.values())
                    or report["protocol"]["test_scored"] is not False):
                raise ValueError("Paired report seal mismatch")
            comparison = load_comparison(self.root)
            rows = {artifact_key(r.task, r.model, r.implementation): r for r in comparison.rows}
            if comparison.status != "ready" or set(rows) != expected:
                raise ValueError("Incomplete paired aggregate")
            return rows, manifest, dictionary
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise ArtifactUnavailable("Paired benchmark metadata unavailable") from None

    def _path(self, key):
        if self.artifact_root is None:
            raise ArtifactUnavailable("Paired inference requires a local V6 runtime")
        path = (self.artifact_root / key / "pipeline.joblib").resolve()
        if not path.is_relative_to(self.artifact_root) or not path.is_file():
            raise ArtifactUnavailable("Paired model file unavailable")
        return path

    @staticmethod
    @lru_cache(maxsize=144)
    def _file_digest(path, size, mtime_ns):
        # Readiness uses a file-stat cached digest; actual deserialization rehashes bytes.
        with path.open("rb") as stream:
            import hashlib
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def ready(self, task, model, impl):
        try:
            key = artifact_key(task, model, impl)
            _, manifest, _ = self._metadata()
            path = self._path(key)
            stat = path.stat()
            return self._file_digest(path, stat.st_size, stat.st_mtime_ns) == manifest["pipelines"][key]
        except (OSError, ArtifactUnavailable):
            return False

    @lru_cache(maxsize=24)
    def _pipeline(self, key):
        rows, manifest, _ = self._metadata()
        try:
            path = self._path(key)
            # Validate the very same bytes that are unpickled, not just a path before opening.
            payload = path.read_bytes()
            if sha256(payload).hexdigest() != manifest["pipelines"][key]:
                raise ArtifactUnavailable("Unexpected paired model bytes")
            bundle = joblib.load(BytesIO(payload))
            labels = rows[key].labels
            if (set(bundle) != {"model", "word", "char", "selector", "labels"}
                    or bundle["labels"] != labels
                    or list(bundle["model"].classes_) != list(range(len(labels)))
                    or (bundle["selector"] is None) != (rows[key].model not in {"decision_tree", "random_forest"})):
                raise ArtifactUnavailable("Invalid paired model structure")
            return bundle
        except Exception:
            raise ArtifactUnavailable("Paired model unavailable or failed verification") from None

    def _matrix(self, bundle, texts):
        _, _, dictionary = self._metadata()
        clean = [normalize(validate_text(text), dictionary, enabled=True)[0] for text in texts]
        x = l2_normalize(hstack((bundle["word"].transform(clean), bundle["char"].transform(clean)), format="csr"))
        if bundle["selector"] is not None:
            return bundle["selector"].transform(x).toarray().astype(np.float32)
        return x

    def performance(self, task, model, impl):
        key = artifact_key(task, model, impl)
        rows, manifest, _ = self._metadata()
        row = rows[key]
        byclass = {v.label: dict(precision=v.precision, recall=v.recall, f1=v.f1, support=v.support)
                   for v in row.per_class}
        return dict(
            run_id=f"v6-paired-{impl}-{task}-{model}-{manifest['pipelines'][key][:12]}",
            model_version=f"v6-paired-{impl}-{manifest['report_sha256'][:12]}",
            dataset_version=DATASET, feature_id="tfidf-word-char-chi2" if model in {"decision_tree", "random_forest"} else "tfidf-word-char",
            context_required=False, accuracy=row.accuracy, macro_f1=row.macro_f1,
            macro_precision=row.precision_macro, macro_recall=row.recall_macro,
            weighted_f1=sum(v.support*v.f1 for v in row.per_class)/row.validation_count,
            evaluation_count=row.validation_count, train_count=row.train_count, synthetic_percent=0,
            labels=row.labels, per_class=byclass, confusion_matrix=row.confusion_matrix,
        )

    def catalog(self, impl):
        items = []
        for task in TASKS:
            for model in MODELS:
                is_ready = self.ready(task, model, impl)
                items.append(dict(model_id=model, task_id=task, owner=OWNERS[model],
                                  status="provisional" if is_ready else "missing",
                                  selected=self.performance(task, model, impl) if is_ready else None,
                                  fallback=None))
        try:
            _, manifest, _ = self._metadata()
            roster = manifest["report_sha256"]
        except ArtifactUnavailable:
            roster = None
        return dict(**IDENTITY, implementation=impl, roster_sha256=roster, items=items,
                    selected_count=sum(row["selected"] is not None for row in items))

    def predict_rows(self, task, model, impl, texts):
        key = artifact_key(task, model, impl)
        if not self.ready(task, model, impl):
            raise ArtifactUnavailable("Paired inference unavailable")
        bundle = self._pipeline(key)
        matrix = self._matrix(bundle, texts)
        estimator = bundle["model"]
        predictions = np.asarray(estimator.predict(matrix), dtype=int)
        labels = bundle["labels"]
        if predictions.shape != (len(texts),) or (predictions < 0).any() or (predictions >= len(labels)).any():
            raise ValueError("Invalid model prediction")
        if hasattr(estimator, "predict_proba"):
            scores = np.asarray(estimator.predict_proba(matrix), dtype=float)
            score_type = "probability_uncalibrated"
            if scores.shape != (len(texts), len(labels)) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1+1e-12)):
                raise ValueError("Invalid probability profile")
            values = np.clip(scores[np.arange(len(texts)), predictions], 0, 1)
        else:
            margins = np.asarray(estimator.decision_function(matrix), dtype=float)
            score_type = "decision_score"
            if margins.ndim == 1 and len(labels) == 2:
                values = np.where(predictions == 1, margins, -margins)
            else:
                if margins.shape != (len(texts), len(labels)):
                    raise ValueError("Invalid margin shape")
                values = margins[np.arange(len(texts)), predictions]
            if not np.isfinite(values).all():
                raise ValueError("Invalid decision score")
        return [dict(label=labels[i], score_type=score_type, score_value=float(v))
                for i, v in zip(predictions, values, strict=True)]

    def predict_payload(self, req):
        predictions, errors = [], []
        for task in req.task_ids:
            for model in req.model_ids:
                item = dict(model_id=model, task_id=task, implementation=req.implementation,
                            context_used=False, fallback_used=False, status="unavailable")
                try:
                    if not task.startswith(req.entity_type + "_"):
                        item.update(status="error")
                        raise ValueError("entity_task_mismatch")
                    start = perf_counter()
                    output = self.predict_rows(task, model, req.implementation, [req.text])[0]
                    perf = self.performance(task, model, req.implementation)
                    item.update(**output, status="ok", latency_ms=(perf_counter()-start)*1000,
                                run_id=perf["run_id"], selected_run_id=perf["run_id"],
                                model_version=perf["model_version"], selection_status="provisional", validation=perf)
                    if req.include_explanation:
                        item["explanation_status"] = "not_available"
                except ArtifactUnavailable:
                    errors.append(dict(model_id=model, task_id=task, code="artifact_unavailable",
                                       message="Selected paired local artifact unavailable; no optimized fallback."))
                except Exception:
                    item["status"] = "error"
                    errors.append(dict(model_id=model, task_id=task, code="inference_failed",
                                       message="Paired inference failed or task does not match entity."))
                predictions.append(item)
        return dict(**IDENTITY, implementation=req.implementation, request_id=uuid4().hex,
                    entity_type=req.entity_type, predictions=predictions, errors=errors,
                    agreement_by_task=agreement(predictions))

    def topic_affinity(self, model, impl, texts):
        key = artifact_key("post_topic", model, impl)
        if not self.ready("post_topic", model, impl):
            raise ArtifactUnavailable("Paired topic model unavailable")
        bundle = self._pipeline(key)
        matrix = self._matrix(bundle, texts)
        estimator = bundle["model"]
        scores = np.asarray(estimator.predict_proba(matrix) if hasattr(estimator, "predict_proba")
                            else estimator.decision_function(matrix), dtype=float)
        labels = bundle["labels"]
        if scores.shape != (len(texts), len(labels)) or not np.isfinite(scores).all():
            raise ValueError("Invalid topic score profile")
        low = scores.min(axis=1, keepdims=True)
        span = scores.max(axis=1, keepdims=True) - low
        weights = np.divide(scores-low, span, out=np.full(scores.shape,.5), where=span>0)
        profiles = [dict(zip(labels, map(float,row), strict=True)) for row in weights]
        perf = self.performance("post_topic", model, impl)
        return dict(affinity=profiles[0], profiles=profiles[1:], run_id=perf["run_id"], model_version=perf["model_version"])
