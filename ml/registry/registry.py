"""Discover immutable local runs and explicitly selected Validation pipelines.

No data loader, estimator fit, or Test evaluation is used by this module.
Joblib files are trusted project artifacts, not user-uploaded files.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
from uuid import uuid4

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ml.preprocessing.data import ROOT, digest
from ml.training.config import registries
from ml.training.features import FEATURES, SparseFeatures

ESTIMATOR_TYPES = {cls.__name__: cls for cls in (MultinomialNB, KNeighborsClassifier, LogisticRegression, LinearSVC, DecisionTreeClassifier, RandomForestClassifier)}


class RegistryError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(condition, code, message):
    if not condition:
        raise RegistryError(code, message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def safe_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value) is not None


def finite_metric(value):
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1


def report_digest_matches(raw, expected):
    """Check data exactly, permitting only Windows/Unix line-ending normalization."""
    lf = raw.replace(b"\r\n", b"\n")
    return expected in {hashlib.sha256(payload).hexdigest()
                        for payload in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def confined(path, root):
    """Reject symlink/junction aliases and paths outside the trusted tree."""
    path = Path(path).absolute()
    root = Path(root).resolve()
    require(path.is_relative_to(root) and path.resolve() == path, "unsafe_path", "Untrusted artifact path")
    return path


class ModelRegistry:
    def __init__(self, root=ROOT, *, selection_files=None, dataset="legacy", bundle_dir=None):
        self.root = Path(root).resolve()
        self.tasks, self.models, self.protocol = registries(self.root)
        require(self.protocol["test"]["enabled"] is False, "test_locked", "This registry supports Validation-only operation")
        require(dataset in {"legacy", "public-v5"}, "dataset_mismatch", "Unknown registry dataset")
        self.public_provenance = None
        if dataset == "public-v5":
            from .v5 import BUNDLE, provenance
            self.public_provenance = provenance(self.root)
            self.protocol = {**self.protocol, "dataset_version": self.public_provenance["dataset_version"]}
            self.bundle_dir = confined(bundle_dir or self.root / BUNDLE, self.root)
            self.model_root = self.bundle_dir / "models"
            default_files = sorted(self.bundle_dir.glob("provisional_config_*.json"))
        else:
            self.bundle_dir = self.root / "artifacts/registry"
            self.model_root = self.root / "artifacts/models"
            default_files = sorted((self.root / "reports").glob("models_*/provisional_config_*.json"))
        self.selection_files = list(selection_files) if selection_files is not None else default_files
        self._runs = {}
        self._selected = {}
        self._fallbacks = {}
        self._issues = []
        self._scan()
        self._select()

    def _issue(self, code, message, *, model_id=None, task_id=None, run_id=None):
        self._issues.append({"code": code, "message": message, "model_id": model_id, "task_id": task_id, "run_id": run_id})

    def _validate_metadata(self, path):
        path = confined(path, self.root)
        model_id, task_id, run_id, filename = path.relative_to(self.model_root).parts
        require(model_id in self.models and task_id in self.tasks and safe_id(run_id) and filename == "metadata.json", "invalid_identity", "Invalid run directory identity")
        m = load_json(path)
        require(isinstance(m, dict) and (m.get("model_id"), m.get("task_id"), m.get("run_id")) == (model_id, task_id, run_id), "invalid_identity", "Run identity does not match folder")
        require(m.get("schema_version") == 1 and m.get("owner") == self.models[model_id]["owner"], "invalid_schema", "Unknown run schema or owner")
        require(m.get("labels") == self.tasks[task_id]["labels"] and m.get("score_type") == self.models[model_id]["score_type"], "invalid_schema", "Label mapping or score semantics mismatch")
        require(m.get("dataset_version") == self.protocol["dataset_version"], "dataset_mismatch", "Run belongs to a different dataset version")
        metrics = m.get("metrics")
        require(isinstance(metrics, dict) and "test" in metrics and metrics["test"] is None, "test_locked", "Test-bearing run excluded from Validation registry")
        # JSON's default parser accepts non-finite values; never publish those to clients.
        json.dumps(metrics, allow_nan=False)
        require(m.get("status") in {"completed", "planned", "blocked", "failed"}, "invalid_schema", "Unknown run status")
        if m["status"] != "completed":
            require(m.get("artifact_path") is None, "invalid_schema", "Incomplete run cannot publish an artifact")
            return m
        require(m.get("mode") in {"cv", "validation"}, "invalid_schema", "Unsupported evaluation mode")
        require(m.get("feature_id") in FEATURES and type(m.get("teencode_enabled")) is bool and type(m.get("context_required")) is bool and (not m["context_required"] or self.tasks[task_id]["entity"] == "comment"), "invalid_schema", "Invalid feature/context configuration")
        require(isinstance(m.get("hyperparameters"), dict) and isinstance(m.get("model_version"), str) and isinstance(m.get("dictionary_version"), str) and m.get("preprocess_version") == (self.public_provenance["preprocess_version"] if self.public_provenance else "1.0.0"), "invalid_schema", "Unsupported preprocessing or parameters")
        for k in ("split_version", "cv_version", "dictionary_sha256", "feature_version", "preprocessing_config_sha256"):
            require(sha256(m.get(k)), "invalid_schema", "Missing provenance checksum")
        if self.public_provenance:
            from .v5 import matches_provenance
            require(matches_provenance(m, self.public_provenance),
                    "dataset_mismatch", "Run differs from the pinned public V5 release")
        else:
            require(m["split_version"] == digest(self.root / "data/splits/split_manifest.csv") and m["cv_version"] == digest(self.root / "data/splits/cv_manifest.csv"), "dataset_mismatch", "Split/CV version differs from the locked manifest")
        for key in ("raw_sha256", "processed_sha256"):
            require(isinstance(m.get(key), dict) and m[key] and all(sha256(v) for v in m[key].values()), "invalid_schema", "Missing dataset provenance checksums")
        metrics_path = confined(path.parent / "metrics.json", self.root)
        require(metrics_path.is_file() and load_json(metrics_path) == metrics, "metrics_mismatch", "Metrics file differs from metadata")
        if m["mode"] == "cv":
            require(m.get("artifact_path") is None and metrics.get("validation") is None and isinstance(metrics.get("cv"), dict), "invalid_schema", "Invalid CV-only run")
            return m
        require(metrics.get("cv") is None and isinstance(metrics.get("validation"), dict) and finite_metric(metrics["validation"].get("macro_f1")), "invalid_schema", "Missing Validation Macro F1")
        require(m.get("artifact_path") == "pipeline.joblib" and sha256(m.get("artifact_sha256")), "unsafe_path", "Invalid pipeline filename or checksum")
        artifact = confined(path.parent / "pipeline.joblib", self.root)
        require(artifact.is_file(), "artifact_missing", "Pipeline artifact is missing")
        require(digest(artifact) == m["artifact_sha256"], "checksum_mismatch", "Pipeline checksum mismatch")
        return m

    def _scan(self):
        candidates = {}
        for path in sorted(self.model_root.glob("*/*/*/metadata.json")):
            model, task, run, _ = path.relative_to(self.model_root).parts
            candidates.setdefault(run, []).append(path)
        for run, paths in candidates.items():
            if len(paths) != 1:
                self._issue("duplicate_run_id", "Run ID occurs in multiple directories", run_id=run if safe_id(run) else None)
                continue
            path = paths[0]
            model, task, _, _ = path.relative_to(self.model_root).parts
            try:
                self._runs[run] = self._validate_metadata(path)
            except RegistryError as exc:
                self._issue(exc.code, str(exc), model_id=model if model in self.models else None, task_id=task if task in self.tasks else None, run_id=run if safe_id(run) else None)
            except (OSError, ValueError, TypeError, KeyError):
                self._issue("invalid_metadata", "Run metadata could not be validated", run_id=run if safe_id(run) else None)

    def _check_selection(self, c, document):
        key = (c["model_id"], c["task_id"])
        m = self._runs.get(c["run_id"])
        require(m is not None and (m["model_id"], m["task_id"]) == key and m["status"] == "completed" and m["mode"] == "validation", "selection_missing", "Selected Validation run unavailable")
        require(c.get("test") is None and c.get("variant") in {"basic", "teencode"} and type(c.get("context")) is bool, "invalid_selection", "Invalid provisional config")
        require(c.get("artifact_sha256") == m["artifact_sha256"] and c.get("feature_id") == m["feature_id"] and c.get("params") == m["hyperparameters"] and c.get("imbalance") == m["imbalance_policy"] and c["context"] == m["context_required"] and (c["variant"] == "teencode") == m["teencode_enabled"] and c.get("validation_macro_f1") == m["metrics"]["validation"]["macro_f1"], "selection_mismatch", "Selected configuration does not match metadata")
        for k in ("dataset_version", "split_version", "cv_version", "dictionary_sha256", "preprocess_version", "dictionary_version", "raw_sha256", "processed_sha256", "preprocessing_config_sha256"):
            # A freshly built public demo can reference the original B/C runs.
            # Check both projection hashes against the runtime independently.
            if self.public_provenance and k == "preprocessing_config_sha256":
                continue
            require(k in document and document[k] == m.get(k), "selection_mismatch", "Selected provenance does not match metadata")
        if self.public_provenance:
            from .v5 import matches_provenance
            require(matches_provenance(document, self.public_provenance) and
                    document.get("owner") == m["owner"], "selection_mismatch",
                    "Selection differs from pinned V5 release or owner")
            cv = m.get("selection_cv", {})
            require(isinstance(cv, dict) and all(finite_metric(cv.get(k)) for k in ("cv_macro_f1","cv_accuracy","cv_std")),
                    "selection_mismatch", "Missing valid grouped CV evidence")
        fallback_id = c.get("fallback_validation_run_id")
        if fallback_id is not None:
            fb = self._runs.get(fallback_id)
            require(m["context_required"] and fb is not None and (fb["model_id"], fb["task_id"]) == key and fb["status"] == "completed" and fb["mode"] == "validation" and not fb["context_required"] and all(fb.get(k) == m.get(k) for k in ("dataset_version", "split_version", "cv_version", "dictionary_sha256", "preprocess_version")), "invalid_fallback", "Declared fallback unavailable or incompatible")
        return key, m["run_id"], fallback_id

    def _select(self):
        claimed = set()
        for path in self.selection_files:
            try:
                path = confined(path, self.root)
                doc = load_json(path)
                require(doc.get("status") == "provisional_pending_team_freeze" and doc.get("test_enabled") is False and isinstance(doc.get("configurations"), list), "invalid_selection", "Only provisional Validation selections accepted")
                if "combined_report_sha256" in doc:
                    report = confined(path.parent / "combined_report.json", self.root)
                    # Git on Linux may check out the exact Windows report with LF instead of CRLF.
                    raw = report.read_bytes() if report.is_file() else b""
                    require(report.is_file() and report_digest_matches(raw, doc["combined_report_sha256"]), "selection_mismatch", "Combined report checksum mismatch")
                    require(load_json(report).get("provisional_selection") == doc["configurations"], "selection_mismatch", "Selection differs from combined report")
                for c in doc["configurations"]:
                    try:
                        key, run, fallback = self._check_selection(c, doc)
                        if key in claimed:
                            self._selected.pop(key, None); self._fallbacks.pop(key, None)
                            self._issue("duplicate_selection", "Conflicting provisional selections", model_id=key[0], task_id=key[1])
                            continue
                        claimed.add(key); self._selected[key] = run
                        if fallback:
                            self._fallbacks[key] = fallback
                    except (RegistryError, KeyError, TypeError) as exc:
                        self._issue(getattr(exc, "code", "invalid_selection"), "Provisional selection rejected")
            except (RegistryError, OSError, ValueError, TypeError, AttributeError) as exc:
                self._issue(getattr(exc, "code", "invalid_selection"), "Selection document rejected")

    def metadata(self, run_id):
        """Safe aggregate metadata for API consumers, no local paths or training rows."""
        if run_id not in self._runs:
            raise RegistryError("run_not_found", "Run not found")
        m = self._runs[run_id]
        allowed = ("schema_version", "run_id", "model_id", "task_id", "owner", "status", "model_version", "mode", "dataset_version", "dataset_release_sha256", "selection_cv", "synthetic_percent", "split_version", "cv_version", "preprocess_version", "dictionary_version", "dictionary_policy", "dictionary_sha256", "artifact_sha256", "feature_version", "feature_id", "teencode_enabled", "context_required", "low_signal", "imbalance_policy", "seed", "labels", "hyperparameters", "score_type", "metrics", "created_at", "environment")
        result = {k: copy.deepcopy(m[k]) for k in allowed if k in m}
        result["selection_status"] = "provisional" if run_id in self._selected.values() else "experimental"
        result["fallback_run_id"] = self._fallbacks.get((m["model_id"], m["task_id"])) if result["selection_status"] == "provisional" else None
        return result

    def list_runs(self, *, model_id=None, task_id=None):
        return [self.metadata(run) for run, m in sorted(self._runs.items()) if (model_id is None or m["model_id"] == model_id) and (task_id is None or m["task_id"] == task_id)]

    def selected(self, model_id, task_id):
        run = self._selected.get((model_id, task_id))
        return self.metadata(run) if run else None

    def coverage(self):
        rows = []
        for model in self.models:
            for task in self.tasks:
                key = (model, task)
                runs = [m for m in self._runs.values() if (m["model_id"], m["task_id"]) == key]
                validation = sum(m.get("status") == "completed" and m.get("mode") == "validation" for m in runs)
                rows.append({"model_id": model, "task_id": task, "owner": self.models[model]["owner"], "status": "provisional" if key in self._selected else "unselected" if validation else "missing", "run_count": len(runs), "validation_run_count": validation, "selected_run_id": self._selected.get(key), "fallback_run_id": self._fallbacks.get(key)})
        return rows

    def index(self):
        return {"schema_version": 1, "stage": "validation_only", "test_enabled": False, "dataset_version": self.protocol["dataset_version"], "run_count": len(self._runs), "selected_count": len(self._selected), "coverage": self.coverage(), "runs": self.list_runs(), "issues": copy.deepcopy(self._issues)}

    def publish(self):
        """Atomically replace generated index only; never write any run directory."""
        path = confined(self.bundle_dir / "index.json", self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f"index-{uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(self.index(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(temp, path)
        finally:
            if temp.exists():
                temp.unlink()
        return path

    def load_pipeline(self, run_id):
        """Hash the exact bytes to be deserialized, and validate fitted bundle identity."""
        m = self._runs.get(run_id)
        require(m is not None and m["status"] == "completed" and m["mode"] == "validation", "artifact_unavailable", "Validation pipeline unavailable")
        path = confined(self.model_root / m["model_id"] / m["task_id"] / run_id / "pipeline.joblib", self.root)
        require(m.get("environment", {}).get("sklearn") == sklearn.__version__, "version_mismatch", "Scikit-learn version differs from artifact")
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise RegistryError("artifact_missing", "Pipeline artifact unavailable") from exc
        require(hashlib.sha256(payload).hexdigest() == m["artifact_sha256"], "checksum_mismatch", "Pipeline checksum mismatch")
        try:
            b = joblib.load(io.BytesIO(payload))
            tr, estimator, dictionary = b["features"], b["estimator"], b["dictionary"]
            require((b["model_id"], b["task_id"], b["labels"], b["score_type"]) == (m["model_id"], m["task_id"], m["labels"], m["score_type"]), "bundle_mismatch", "Pipeline identity mismatch")
            require(isinstance(tr, SparseFeatures) and tr.feature_id == m["feature_id"] and tr.variant == ("teencode" if m["teencode_enabled"] else "basic") and tr.context == m["context_required"] and dictionary["dictionary_version"] == m["dictionary_version"], "bundle_mismatch", "Pipeline preprocessing mismatch")
            if self.public_provenance:
                from ml.preprocessing.text import independent_seed, load_dictionary
                require(b.get("dataset_version") == self.public_provenance["dataset_version"] and
                        dictionary == independent_seed(load_dictionary(self.root / "configs/teencode.json")),
                        "bundle_mismatch", "V5 preprocessing identity mismatch")
            require(set(estimator.classes_) == set(m["labels"]) and isinstance(estimator, ESTIMATOR_TYPES[self.models[m["model_id"]]["estimator"]]), "bundle_mismatch", "Estimator type or labels mismatch")
            require(all(estimator.get_params().get(k) == v for k, v in m["hyperparameters"].items()) and estimator.n_features_in_ == m["metrics"]["validation"]["feature_dimension"], "bundle_mismatch", "Estimator configuration or dimension mismatch")
        except RegistryError:
            raise
        except Exception as exc:
            raise RegistryError("artifact_invalid", "Pipeline could not be loaded or validated") from exc
        return b
