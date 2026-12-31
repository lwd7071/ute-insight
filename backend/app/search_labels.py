"""Offline predicted-label snapshot for search; never substitutes gold labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ml.inference.core import predict_rows
from ml.registry import ModelRegistry
from .corpus import Corpus
from .schemas import SearchLabels

TASKS = {
    'post': {'post_topic': 'topic', 'post_sentiment': 'sentiment', 'post_spam': 'is_spam'},
    'comment': {'comment_role': 'comment_role', 'comment_sentiment': 'sentiment', 'comment_spam': 'is_spam'},
}

class LabelsUnavailable(ValueError):
    pass


def fingerprint(corpus):
    # Bind to actual visible inputs, not gold labels or locked Test rows.
    h = hashlib.sha256()
    for row in corpus.records:
        h.update(json.dumps([row.entity, row.id, row.post_id, row.split, row.text_basic, row.text_clean],
                            ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()


def selected_runs(registry, model_id=None):
    if model_id is not None and model_id not in registry.models:
        raise LabelsUnavailable('Unknown model.')
    result = {}
    for tasks in TASKS.values():
        for task in tasks:
            choices = [registry.selected(m, task) for m in ([model_id] if model_id else registry.models)]
            choices = [m for m in choices if m is not None]
            if not choices:
                raise LabelsUnavailable('One or more selected Validation artifacts are unavailable.')
            best = sorted(choices, key=lambda m: (-m['metrics']['validation']['macro_f1'], m['model_id'], m['run_id']))[0]
            result[task] = {k: best[k] for k in ('model_id', 'run_id', 'model_version', 'artifact_sha256')}
    return result


def policy_name(model_id):
    return model_id if model_id else 'best_per_task_validation'


def snapshot_path(root, model_id):
    # Only called with validated model IDs (schema or selected_runs).
    return Path(root) / 'artifacts' / 'search' / f'labels_{policy_name(model_id)}.json'


def build_snapshot(corpus, registry, root, model_id=None):
    """Run fitted registered pipelines offline over safe Train/Validation text.

    This is search metadata, not a classification evaluation. No fitting, Test,
    or gold target is used during prediction. Row-local style features reflect
    anonymized text, not original raw PII-bearing text.
    """
    if registry.protocol['dataset_version'] != corpus.version:
        raise LabelsUnavailable('Registry dataset mismatch.')
    runs = selected_runs(registry, model_id)
    labels = {f'{r.entity}:{r.id}': {} for r in corpus.records}
    for entity, tasks in TASKS.items():
        rows = [r for r in corpus.records if r.entity == entity]
        for task, field in tasks.items():
            bundle = registry.load_pipeline(runs[task]['run_id'])
            # All comments have parent text; include only when artifact expects it.
            for start in range(0, len(rows), 128):
                batch = rows[start:start+128]
                texts = [r.text_basic for r in batch]
                contexts = [corpus.posts[r.post_id].text_basic for r in batch] if bundle['features'].context else None
                predictions = predict_rows(bundle, texts, contexts)
                if len(predictions) != len(batch):
                    raise LabelsUnavailable('Incomplete predictions.')
                for row, pred in zip(batch, predictions):
                    labels[f'{entity}:{row.id}'][field] = pred['label']
    document = {'schema_version': 1, 'dataset_version': corpus.version, 'test_enabled': False,
                'corpus_sha256': fingerprint(corpus), 'policy': policy_name(model_id),
                'runs': runs, 'labels': labels}
    # Validate before publishing; atomic replace avoids half-written snapshots.
    validate_snapshot(document, corpus, registry, model_id)
    target = snapshot_path(root, model_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent, delete=False) as f:
        json.dump(document, f, ensure_ascii=False, sort_keys=True)
        tmp = Path(f.name)
    try:
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return target


def validate_snapshot(doc, corpus, registry, model_id):
    runs = selected_runs(registry, model_id)
    if not isinstance(doc, dict):
        raise LabelsUnavailable('Invalid search snapshot schema.')
    if (doc.get('schema_version') != 1 or doc.get('test_enabled') is not False or
            doc.get('dataset_version') != corpus.version or doc.get('corpus_sha256') != fingerprint(corpus) or
            registry.protocol['dataset_version'] != corpus.version or
            doc.get('policy') != policy_name(model_id) or doc.get('runs') != runs):
        raise LabelsUnavailable('Search label snapshot is stale or incompatible.')
    values = doc.get('labels')
    if not isinstance(values, dict) or set(values) != {f'{r.entity}:{r.id}' for r in corpus.records}:
        raise LabelsUnavailable('Search label snapshot coverage mismatch.')
    labels = {}
    for row in corpus.records:
        raw = values[f'{row.entity}:{row.id}']
        if not isinstance(raw, dict) or set(raw) != set(TASKS[row.entity].values()):
            raise LabelsUnavailable('Search label schema mismatch.')
        labels[(row.entity, row.id)] = SearchLabels(**raw)
    public_runs = {task: {k: run[k] for k in ('model_id', 'run_id', 'model_version')} for task, run in runs.items()}
    return labels, public_runs


def load_snapshot(corpus, registry, root, model_id=None):
    # Validate ID before deriving any local filename. No user-controlled paths.
    selected_runs(registry, model_id)
    try:
        doc = json.loads(snapshot_path(root, model_id).read_text(encoding='utf-8'))
        return validate_snapshot(doc, corpus, registry, model_id)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise LabelsUnavailable('Verified offline predicted labels unavailable; rebuild the snapshot.') from exc


def main():
    parser = argparse.ArgumentParser(description='Build offline search label snapshot from registered Validation artifacts.')
    parser.add_argument('--model', default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    corpus = Corpus(root)
    registry = ModelRegistry(root)
    try:
        result = build_snapshot(corpus, registry, root, args.model)
    except LabelsUnavailable as exc:
        parser.exit(2, f'{exc}\n')
    print(f'Created {result.name}; {len(corpus.records)} visible records; no Test or training.')


if __name__ == '__main__':
    main()
