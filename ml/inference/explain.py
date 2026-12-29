"""Read-only, privacy-minimizing explanations of fitted NB and KNN pipelines."""
import numpy as np
from scipy import sparse

from ml.preprocessing.feature_pipeline import META

SUPPORTED = {"naive_bayes", "knn"}
TOP_FEATURES = 8


def feature_blocks(transformer):
    """Resolve fitted feature offsets without returning vocabulary strings."""
    blocks, offset = [], 0
    for field, vectorizer in transformer.blocks:
        kind = ("char" if vectorizer.analyzer == "char" else
                "bow" if transformer.feature_id == "bow" else "word")
        size = len(vectorizer.vocabulary_)
        name = f"{'post_context' if field.startswith('post_') else 'input'}_{kind}"
        blocks.append((name, offset, offset + size))
        offset += size
    if transformer.scaler is not None:
        blocks.append(("input_metadata", offset, offset + len(META)))
    return blocks


def nb_explanation(bundle, matrix, predicted):
    estimator = bundle["estimator"]
    classes = list(map(str, estimator.classes_))
    winner = classes.index(predicted)
    logs = estimator.predict_log_proba(matrix)[0]
    rival = max((i for i in range(len(classes)) if i != winner), key=lambda i: logs[i])
    row = sparse.csr_matrix(matrix)
    row.sum_duplicates()
    row.eliminate_zeros()
    indices, values = row.indices, row.data
    contributions = values * (estimator.feature_log_prob_[winner, indices] - estimator.feature_log_prob_[rival, indices])
    prior = float(estimator.class_log_prior_[winner] - estimator.class_log_prior_[rival])
    margin = float(logs[winner] - logs[rival])
    blocks = feature_blocks(bundle["features"])
    if blocks[-1][2] != row.shape[1] or not np.isclose(prior + contributions.sum(), margin, atol=1e-8, rtol=1e-8):
        raise ValueError("NB explanation does not reconstruct log odds")

    def entry(i):
        idx = int(indices[i])
        name, start, _ = next(b for b in blocks if b[1] <= idx < b[2])
        return {"feature_index": idx, "block": name,
                "metadata_name": META[idx - start] if name == "input_metadata" else None,
                "value": float(values[i]), "log_odds_contribution": float(contributions[i])}

    positive = sorted(np.flatnonzero(contributions > 0), key=lambda i: (-contributions[i], indices[i]))[:TOP_FEATURES]
    negative = sorted(np.flatnonzero(contributions < 0), key=lambda i: (contributions[i], indices[i]))[:TOP_FEATURES]
    shown = positive + negative
    return {"method": "nb_log_odds", "predicted_label": predicted, "comparison_label": classes[rival],
            "prior_log_odds": prior, "log_odds_margin": margin,
            "class_probabilities": {c: float(np.exp(logs[i])) for i, c in enumerate(classes)},
            "active_feature_count": int(row.nnz),
            "supporting_features": [entry(i) for i in positive], "opposing_features": [entry(i) for i in negative],
            "other_feature_contribution": float(contributions.sum() - contributions[shown].sum()),
            "block_contributions": [{"block": name, "log_odds_contribution": float(contributions[(indices >= start) & (indices < end)].sum())} for name, start, end in blocks]}


def knn_explanation(bundle, matrix, predicted):
    estimator = bundle["estimator"]
    distances, indices = estimator.kneighbors(matrix)
    distances, indices = distances[0], indices[0]
    # sklearn stores encoded labels in fitted sample order, including oversampling.
    # Runtime registry pins sklearn version; no original row IDs are necessary.
    classes = list(map(str, estimator.classes_))
    encoded = np.asarray(estimator._y)[indices]
    if encoded.ndim != 1 or not np.isfinite(distances).all() or (distances < 0).any():
        raise ValueError("Unsupported KNN neighborhood")
    if estimator.weights == "uniform":
        weights = np.ones(len(distances))
    elif estimator.weights == "distance":
        # Match sklearn: exact matches suppress all nonzero-distance votes.
        weights = ((distances == 0).astype(float) if (distances == 0).any() else 1.0 / distances)
    else:
        raise ValueError("Unsupported KNN weighting")
    weights = weights / weights.sum()
    votes = np.bincount(encoded, weights=weights, minlength=len(classes))
    actual = estimator.predict_proba(matrix)[0]
    if not np.allclose(votes, actual, rtol=1e-9, atol=1e-12) or classes[int(np.argmax(votes))] != predicted:
        raise ValueError("KNN explanation does not reconstruct prediction")
    return {"method": "knn_neighbor_vote", "predicted_label": predicted,
            "metric": estimator.metric, "weights": estimator.weights, "k": int(estimator.n_neighbors),
            "class_vote_shares": {c: float(votes[i]) for i, c in enumerate(classes)},
            "neighbors": [{"rank": i + 1, "label": classes[int(label)], "distance": float(distance), "vote_share": float(weight)}
                          for i, (label, distance, weight) in enumerate(zip(encoded, distances, weights))],
            "reference_population": "effective_fitted_train_samples", "unique_original_rows_guaranteed": False}


def explain_prediction(bundle, matrix, predicted):
    if matrix.shape[0] != 1:
        raise ValueError("Explanation requires one query")
    if bundle["model_id"] == "naive_bayes":
        return nb_explanation(bundle, matrix, predicted)
    if bundle["model_id"] == "knn":
        return knn_explanation(bundle, matrix, predicted)
    return None
