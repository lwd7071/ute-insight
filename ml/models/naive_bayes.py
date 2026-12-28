"""Owner A: Multinomial Naive Bayes for nonnegative sparse text features."""
from sklearn.naive_bayes import MultinomialNB

MODEL_ID = "naive_bayes"


def build_estimator(params: dict, seed: int):
    """Return an unfitted model; deterministic, with no data access."""
    unknown = set(params) - {"alpha", "fit_prior"}
    if unknown:
        raise ValueError(f"Unsupported Naive Bayes parameters: {sorted(unknown)}")
    return MultinomialNB(**({"alpha": 1.0, "fit_prior": True} | params))
