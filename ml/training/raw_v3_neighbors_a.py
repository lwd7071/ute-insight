"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np

from ml.models.knn import GuardedKNeighborsClassifier
from ml.training.group_regularization_a import distinct_probs


class GroupDiverseKNN(GuardedKNeighborsClassifier):
    def fit(self, X, y, *, groups):
        self.train_groups_ = np.asarray(groups)
        return super().fit(X, y)

    def predict_proba(self, X):
        return distinct_probs(
            self, X, self.train_groups_, self.classes_, self.n_neighbors
        )

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
