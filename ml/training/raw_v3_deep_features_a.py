"""Dependencies of the retained V6 classifiers and paired experiments."""

from scipy import sparse
from sklearn.feature_selection import SelectKBest, chi2

from ml.training.hybrid_refinement_a import cues


class CueFeatures:
    def __init__(self, base, use_cues, select):
        self.base = base
        self.variant = base.variant
        self.context = base.context
        self.use_cues = use_cues
        self.select = select
        self.selector = None

    def assemble(self, X, rows):
        if self.use_cues:
            return sparse.hstack([X, sparse.csr_matrix(0.5 * cues(rows))], format="csr")
        return X

    def fit_matrix(self, X, rows, y):
        if self.select:
            self.selector = SelectKBest(chi2, k=min(self.select, X.shape[1])).fit(X, y)
            X = self.selector.transform(X)
        return self.assemble(X, rows)

    def transform(self, rows):
        X = self.base.transform(rows)
        if self.selector is not None:
            X = self.selector.transform(X)
        return self.assemble(X, rows)
