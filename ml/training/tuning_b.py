"""Owner B: hyperparameter tuning and controlled ablations on locked Train CV.

All decisions use grouped 3-fold CV on Train. Outer Validation is only used
for reporting preselected configurations; the Test split stays locked.
"""
from collections import OrderedDict
from datetime import datetime, timezone
from itertools import product
import json
import warnings
from pathlib import Path
import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning

from ml.evaluation.metrics import classification_metrics
from ml.preprocessing.data import ROOT, digest, read_csv, write_csv, write_json
from ml.training.config import default_params, estimator_factory, read_yaml, registries
from ml.training.data import LockedDataset, require
from ml.training.feature_audit import audit_feature_bundle, FEATURE_ORDER
from ml.training.runner import prepare_partitions, evaluate_prepared, evaluate_scores, run
from ml.registry import ModelRegistry

MODELS = ("logistic_regression", "svm")
RULE = "highest mean grouped Train-CV Macro F1; lower std; prefer no class weighting, no context, basic, simpler feature, C nearest 1, candidate ID"
PROVENANCE = ("dataset_version", "split_version", "cv_version", "dictionary_sha256", "preprocess_version",
              "dictionary_version", "raw_sha256", "processed_sha256", "preprocessing_config_sha256")
OUT = ROOT / "reports/models_b"


def grid(model_id):
    config = read_yaml(ROOT / "configs/models" / f"{model_id}.yaml")
    space = config["search_space"]
    for C, weight in product(space["C"], space["class_weight"]):
        yield config["baseline_params"] | {"C": C, "class_weight": weight}


def candidate_key(params, feature, variant, context):
    return json.dumps([params, feature, variant, context], sort_keys=True, separators=(",", ":"))


def rank(t):
    return (not t["converged"], -t["cv_macro_f1_mean"], t["cv_macro_f1_std"],
            t["params"]["class_weight"] is not None, t["context"], t["variant"] != "basic",
            FEATURE_ORDER.index(t["feature_id"]), abs(np.log10(t["params"]["C"])), t["candidate_id"])


def choose(trials):
    winner = min(trials, key=rank)
    require(winner["converged"], "No fully converged candidate for this experiment")
    return winner


def convergence(est, captured):
    n = np.asarray(est.n_iter_, dtype=int).reshape(-1)
    messages = [str(w.message) for w in captured if issubclass(w.category, ConvergenceWarning)]
    return bool(not messages and np.all(n < est.max_iter)), n.tolist(), messages


class CVTask:
    """Cache only exact task/fold/feature sets; never share fitted features across folds."""
    def __init__(self, dataset, task_id, task, models, protocol):
        self.dataset, self.task_id, self.task, self.models, self.protocol = dataset, task_id, task, models, protocol
        self.cache = OrderedDict()
        self.parts = {}
        self.trials = {m: {} for m in MODELS}
        self.audits = []
        self.stage_rows = []

    def partitions(self, context):
        if context not in self.parts:
            outer = {eid for (kind, eid), r in self.dataset.manifest.items()
                     if kind == self.task["entity"] and r["split"] == "train"}
            used = []
            folds = []
            for fold in range(3):
                fit, held, dictionary = self.dataset.partitions(self.task_id, self.task, fold=fold, context=context)
                a, b = {r["entity_id"] for r in fit}, {r["entity_id"] for r in held}
                require(a | b == outer and not a & b, "CV escaped locked Train")
                require(all(r["split"] == "train" for r in fit) and
                        all(r["split"] == "cv_validation" for r in held), "Bad CV split")
                require(dictionary["dictionary_version"].endswith("-seed-only"), "CV dictionary not independent")
                used.extend(b)
                folds.append((fit, held))
            require(len(used) == len(outer) and set(used) == outer, "CV held IDs not covered exactly once")
            self.parts[context] = folds
        return self.parts[context]

    def prepare(self, feature, variant, context):
        key = (feature, variant, context)
        if key not in self.cache:
            prepared = []
            for fold, (fit, held) in enumerate(self.partitions(context)):
                p = prepare_partitions(fit, held, feature_id=feature, variant=variant, context=context)
                audit = audit_feature_bundle(p, fit, held, feature_id=feature, variant=variant, context=context)
                self.audits.append({"task_id": self.task_id, "fold": fold, "variant": variant, "context": context, **audit})
                prepared.append(p)
            self.cache[key] = prepared
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def trial(self, model, params, feature="tfidf_word", variant="basic", context=False, stage="tuning"):
        key = candidate_key(params, feature, variant, context)
        items = self.trials[model]
        if key not in items:
            require(len(items) < self.protocol["cv"]["max_trials_per_model_task"], "CV budget exceeded")
            metrics, iterations, msgs, good = [], [], [], []
            for p in self.prepare(feature, variant, context):
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always", ConvergenceWarning)
                    _, est, m, preds = evaluate_prepared(estimator_factory(model, self.models), params,
                        self.protocol["seed"], self.task, p, score_type=self.models[model]["score_type"], imbalance="none")
                require([r["entity_id"] for r in preds] == [r["entity_id"] for r in p["held"]]
                        and all(r["split"] == "cv_validation" for r in preds), "Prediction outside CV fold")
                require(est.get_params()["C"] == params["C"] and est.get_params()["class_weight"] == params["class_weight"],
                        "Estimator differs from candidate")
                require(np.isfinite(est.coef_).all() and np.isfinite(est.intercept_).all(), "Non-finite estimator")
                ok, n, notes = convergence(est, captured)
                good.append(ok)
                iterations.append(n)
                msgs.extend(notes)
                metrics.append(m)
            scores = [m["macro_f1"] for m in metrics]
            items[key] = {"model_id": model, "task_id": self.task_id, "candidate_id": f"{model}-{self.task_id}-{len(items)+1:02d}",
                "params": dict(params), "feature_id": feature, "variant": variant, "context": context,
                "imbalance": "none", "cv_macro_f1_mean": float(np.mean(scores)),
                "cv_macro_f1_std": float(np.std(scores)), "cv_accuracy_mean": float(np.mean([m["accuracy"] for m in metrics])),
                "fold_macro_f1": scores, "fold_metrics": metrics, "converged": all(good), "fold_iterations": iterations,
                "convergence_warnings": msgs, "heldout_fit_count": 0}
        t = items[key]
        if not any(x["candidate_id"] == t["candidate_id"] and x["stage"] == stage for x in self.stage_rows):
            self.stage_rows.append({"stage": stage, **t})
        return t

    def execute(self):
        tuning, features, teencode, context, final = {}, {}, {}, {}, {}
        for model in MODELS:
            tuning[model] = choose([self.trial(model, p) for p in grid(model)])
            print(f"CV tuning {self.task_id} {model}: {tuning[model]['cv_macro_f1_mean']:.4f} "
                  f"C={tuning[model]['params']['C']} weight={tuning[model]['params']['class_weight']}", flush=True)
        by_feature = {m: [] for m in MODELS}
        for f in FEATURE_ORDER:
            for m in MODELS:
                by_feature[m].append(self.trial(m, tuning[m]["params"], feature=f, stage="feature_ablation"))
        for m in MODELS:
            features[m] = choose(by_feature[m])
            print(f"CV feature {self.task_id} {m}: {features[m]['feature_id']}", flush=True)
        for m in MODELS:
            args = dict(params=tuning[m]["params"], feature=features[m]["feature_id"], stage="teencode_ablation")
            teencode[m] = choose([self.trial(m, variant=v, **args) for v in ("basic", "teencode")])
            print(f"CV teencode {self.task_id} {m}: {teencode[m]['variant']}", flush=True)
        for m in MODELS:
            args = dict(params=tuning[m]["params"], feature=features[m]["feature_id"], variant=teencode[m]["variant"])
            if self.task["entity"] == "comment":
                context[m] = choose([self.trial(m, context=c, stage="context_ablation", **args) for c in (False, True)])
            else:
                context[m] = teencode[m]
            # Tune and ablation stages are sequential. The final CV winner is
            # chosen without consulting outer Validation, including earlier trials.
            final[m] = choose(list(self.trials[m].values()))
            fallback = choose([t for t in self.trials[m].values() if not t["context"]]) if final[m]["context"] else None
            print(f"CV final {self.task_id} {m}: {final[m]['cv_macro_f1_mean']:.4f} "
                  f"{final[m]['feature_id']}/{final[m]['variant']}/context={final[m]['context']}", flush=True)
            final[m] = {"model_id": m, "task_id": self.task_id, "tuning": tuning[m],
                        "feature_winner": features[m], "teencode_winner": teencode[m],
                        "context_winner": context[m] if self.task["entity"] == "comment" else None,
                        "winner": final[m], "fallback": fallback, "unique_cv_trials": len(self.trials[m])}
        return list(final.values())


def audit_validation(output, meta, dataset, task, trial, captured):
    fit, val, _ = dataset.partitions(meta["task_id"], task, context=trial["context"])
    require(meta["mode"] == "validation" and meta["metrics"]["test"] is None and meta["metrics"]["cv"] is None,
            "Invalid evaluation mode")
    require(all(meta[k] == v for k, v in dataset.provenance.items()), "Provenance mismatch")
    require(meta["hyperparameters"] == trial["params"] and meta["feature_id"] == trial["feature_id"]
            and meta["teencode_enabled"] == (trial["variant"] == "teencode")
            and meta["context_required"] == trial["context"], "Config mismatch")
    path = output / "pipeline.joblib"
    require(digest(path) == meta["artifact_sha256"], "Artifact checksum mismatch")
    bundle = joblib.load(path)  # trusted, just produced by shared local training runner
    tr, est = bundle["features"], bundle["estimator"]
    X_train, X_val = tr.transform(fit), tr.transform(val)
    audit = audit_feature_bundle({"transformer": tr, "X_train": X_train, "X_held": X_val}, fit, val,
                                 feature_id=trial["feature_id"], variant=trial["variant"], context=trial["context"])
    pred = est.predict(X_val)
    scores, positive = evaluate_scores(est, X_val, pred, meta["score_type"])
    saved = read_csv(output / "predictions.csv")
    require([r["entity_id"] for r in saved] == [r["entity_id"] for r in val]
            and all(r["split"] == "validation" for r in saved)
            and [r["true_label"] for r in saved] == [r["label"] for r in val], "Invalid Validation rows")
    np.testing.assert_array_equal([r["predicted_label"] for r in saved], pred)
    np.testing.assert_allclose([float(r["score_value"]) for r in saved], scores)
    ref = classification_metrics([r["label"] for r in val], pred, task["labels"], spam_scores=positive)
    m = meta["metrics"]["validation"]
    require(all(m[k] == v for k, v in ref.items()), "Validation metrics mismatch")
    ok, n, notes = convergence(est, captured)
    require(ok, "Outer Validation model did not converge")
    require(np.isfinite(est.coef_).all() and np.isfinite(est.intercept_).all(), "Non-finite coefficients")
    return {"candidate_id": trial["candidate_id"], "run_id": meta["run_id"],
            "artifact_dir": output.relative_to(ROOT).as_posix(), "artifact_sha256": meta["artifact_sha256"],
            "metrics": m, "environment": meta["environment"], "converged": ok, "iterations": n,
            "convergence_warnings": notes, "coef_shape": list(est.coef_.shape),
            "intercepts": np.asarray(est.intercept_).tolist(),
            "coef_l2_norms": np.linalg.norm(est.coef_, axis=1).tolist(), "audit": audit,
            "test_evaluated": False}


def evaluate_outer(dataset, task, trial):
    print(f"Outer Validation {trial['candidate_id']}...", flush=True)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        output, meta = run(trial["model_id"], trial["task_id"], mode="validation", params=trial["params"],
                           feature_id=trial["feature_id"], variant=trial["variant"], context=trial["context"], imbalance="none")
    result = audit_validation(output, meta, dataset, task, trial, captured)
    print(f"OK Validation F1={result['metrics']['macro_f1']:.4f} {result['run_id']}", flush=True)
    return result


def selection_row(trial, result, fallback=None):
    return {"model_id": trial["model_id"], "task_id": trial["task_id"], "run_id": result["run_id"],
            "artifact_sha256": result["artifact_sha256"], "feature_id": trial["feature_id"],
            "params": trial["params"], "imbalance": "none", "variant": trial["variant"], "context": trial["context"],
            "validation_macro_f1": result["metrics"]["macro_f1"],
            "fallback_validation_run_id": fallback["run_id"] if fallback else None, "test": None}


def publish_provisional(dataset, selected):
    selection_path = OUT / "provisional_config_b.json"
    prior = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else None
    if prior is not None:
        require(prior.get("selection_purpose") == "baseline_demo_only_not_tuned",
                "Existing tuned selection; refuse to overwrite without review")
    candidate = OUT / "candidate_tuned_config.json"
    doc = {"schema_version": 1, "status": "provisional_pending_team_freeze",
           "selection_purpose": "tuned_by_grouped_train_cv_not_final_freeze",
           "selection_rule": RULE, "test_enabled": False,
           **{k: dataset.provenance[k] for k in PROVENANCE}, "configurations": selected}
    write_json(candidate, doc)
    reg = ModelRegistry(ROOT, selection_files=[candidate])
    for c in selected:
        m = reg.selected(c["model_id"], c["task_id"])
        require(m is not None and m["run_id"] == c["run_id"], "Registry rejected candidate")
    if prior is not None:
        archive = OUT / "baseline_demo_config.json"
        require(not archive.exists(), "Baseline selection backup exists; review before replacing")
        write_json(archive, prior)
    candidate.replace(selection_path)
    reg = ModelRegistry()
    for c in selected:
        m = reg.selected(c["model_id"], c["task_id"])
        require(m is not None and m["run_id"] == c["run_id"], "Active selection failed")
    reg.publish()


def main():
    tasks, models, protocol = registries()
    require(protocol["cv"]["folds"] == 3 and not protocol["test"]["enabled"], "Protocol mismatch")
    dataset = LockedDataset(ROOT, dataset_version=protocol["dataset_version"])
    require(all(r["split"] != "test" for r in dataset.rows.values()), "Test retained")
    all_trials, stages, selections, audits = [], [], [], []
    for task_id, task in tasks.items():
        cv = CVTask(dataset, task_id, task, models, protocol)
        selections.extend(cv.execute())
        all_trials.extend(t for m in MODELS for t in cv.trials[m].values())
        stages.extend(cv.stage_rows)
        audits.extend(cv.audits)
        del cv
        # Checkpoint aggregate progress only; not a selection until all CV is done.
        write_json(ROOT / "artifacts/models_b/tuning_cv_progress.json", {"completed_tasks": len(selections)//2,
                   "test_evaluated": False, "trials": all_trials, "stage_rows": stages,
                   "cv_selections": selections, "audits": audits})
    require(len(selections) == 12 and len({(s["model_id"],s["task_id"]) for s in selections}) == 12,
            "Incomplete CV selection")
    # Save choices before any outer-Validation score is calculated.
    write_json(OUT / "cv_selected_configs.json", {"rule": RULE, "test_evaluated": False,
               "dataset_version": dataset.version, "selections": selections})
    validated, selected = {}, []
    for s in selections:
        # Predeclared Validation comparisons: tuning winner, feature winner,
        # TCN winner, context winner, final CV winner, and no-context fallback.
        for name in ("tuning", "feature_winner", "teencode_winner", "context_winner", "winner", "fallback"):
            t = s[name]
            if t is not None and t["candidate_id"] not in validated:
                validated[t["candidate_id"]] = evaluate_outer(dataset, tasks[t["task_id"]], t)
        final = s["winner"]
        selected.append(selection_row(final, validated[final["candidate_id"]],
                        validated[s["fallback"]["candidate_id"]] if s["fallback"] else None))
    baseline = json.loads((OUT / "baseline_report.json").read_text(encoding="utf-8"))
    baseline_map = {(x["model_id"], x["task_id"]): x["metrics"] for x in baseline["runs"]}
    summary = []
    for s in selections:
        t = s["winner"]
        v = validated[t["candidate_id"]]
        prior = baseline_map[t["model_id"], t["task_id"]]
        m = v["metrics"]
        summary.append({"model_id": t["model_id"], "task_id": t["task_id"], "C": t["params"]["C"],
                        "class_weight": t["params"]["class_weight"] or "none", "feature_id": t["feature_id"],
                        "variant": t["variant"], "context": t["context"], "cv_macro_f1": t["cv_macro_f1_mean"],
                        "cv_std": t["cv_macro_f1_std"], "baseline_val_macro_f1": prior["macro_f1"],
                        "tuned_val_macro_f1": m["macro_f1"], "delta_val_macro_f1": m["macro_f1"] - prior["macro_f1"],
                        "baseline_val_accuracy": prior["accuracy"], "tuned_val_accuracy": m["accuracy"],
                        "run_id": v["run_id"], "fallback_run_id": (validated[s["fallback"]["candidate_id"]]["run_id"] if s["fallback"] else ""),
                        "unique_cv_trials": s["unique_cv_trials"], "converged": v["converged"]})
    stage_csv = []
    for t in stages:
        stage_csv.append({"stage": t["stage"], "model_id": t["model_id"], "task_id": t["task_id"],
                          "candidate_id": t["candidate_id"], "C": t["params"]["C"],
                          "class_weight": t["params"]["class_weight"] or "none", "feature_id": t["feature_id"],
                          "variant": t["variant"], "context": t["context"], "cv_macro_f1": t["cv_macro_f1_mean"],
                          "cv_std": t["cv_macro_f1_std"], "cv_accuracy": t["cv_accuracy_mean"], "converged": t["converged"]})
    write_csv(OUT / "tuning_ablation_trials.csv", stage_csv)
    write_csv(OUT / "tuning_ablation_summary.csv", summary)
    write_json(OUT / "tuning_ablation_report.json", {"created_at": datetime.now(timezone.utc).isoformat(),
               **dataset.provenance, "selection_rule": RULE, "test_evaluated": False,
               "cv_trials": len(all_trials), "cv_fits": len(all_trials)*3, "validation_runs": len(validated),
               "trials": all_trials, "stage_rows": stages, "selections": selections, "validation": validated,
               "provisional_selection": selected, "fold_audits": audits})
    lines = ["# B04 — Tuning và Ablation của LR/SVM", "",
             "Chỉ dùng Train 3-fold group CV để chọn cấu hình. Outer Validation chỉ đánh giá các cấu hình đã chọn; Test khóa.",
             "", f"{len(all_trials)} cấu hình CV duy nhất ({len(all_trials)*3} lần fit), {len(validated)} lượt Validation.",
             "Tuning thử C 0.01/0.1/1/10 và class_weight none/balanced. Feature so sánh BoW, word TF-IDF, char TF-IDF, hybrid và hybrid+metadata. Teencode ON/OFF và context ON/OFF với comment, cố định các yếu tố đã chọn ở bước trước.",
             "", "| Model | Task | C | Weight | Feature | Text | Context | F1 CV | F1 Val baseline | F1 Val tuned |",
             "|---|---|---:|---|---|---|---|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['model_id']} | {r['task_id']} | {r['C']} | {r['class_weight']} | {r['feature_id']} | "
                     f"{r['variant']} | {r['context']} | {r['cv_macro_f1']:.4f} | {r['baseline_val_macro_f1']:.4f} | {r['tuned_val_macro_f1']:.4f} |")
    lines += ["", "Kết quả tốt nhất trên CV không đảm bảo Validation tăng ở mọi task. Đặc biệt post_sentiment có ít mẫu positive; Macro F1 và recall từng lớp cần được xem cùng support.",
              "Lựa chọn vẫn là provisional, không phải Test hoặc team freeze. Model context có fallback comment-only được chọn bằng CV.",
              "Artifacts và dự đoán cá nhân chỉ ở máy local; báo cáo chứa aggregate metrics và run ID.",
              "", "Chạy: python -m ml.training.tuning_b", ""]
    (OUT / "TUNING_ABLATION.md").write_text("\n".join(lines), encoding="utf-8")
    publish_provisional(dataset, selected)
    print(f"Done: {len(all_trials)} CV configs, {len(validated)} outer Validation runs, 12 provisional pairs; Test locked.", flush=True)


if __name__ == "__main__":
    main()
