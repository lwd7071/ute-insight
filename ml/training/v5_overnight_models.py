"""Experimental fold-local linguistic features, NB, and weighted KNN for V5."""

from collections import Counter
import re
import unicodedata

import numpy as np
from scipy import sparse

from ml.preprocessing.text import TOKEN, anonymize
from ml.training.v5_focus_cues import cues
from ml.training.v5_focus_models import TextFeatures, cue_matrix, fit_nb, group_weights, neighbors
from ml.training.v5_focus_models import representation

ROLE_PATTERNS = [re.compile(pattern, re.I) for pattern in (
    r"\b(?:cảm ơn|cám ơn|thanks|tks|thank you|đa tạ|đội ơn)\b",
    r"\b(?:cho (?:mình|em|tớ) hỏi|vậy còn|cho hỏi|sao vậy|ở đâu|bao lâu|được không|khi nào|bao nhiêu)\b",
    r"\b(?:bạn (?:nên|có thể|vào|cứ|lên|thử)|cứ (?:vào|lên|làm|thử)|bạn xem|vào trang|làm theo|liên hệ)\b",
    r"\b(?:theo mình|mình nghĩ|mình thấy|tôi nghĩ|tớ nghĩ|cá nhân|ý kiến|chắc là|hình như)\b",
    r"\b(?:cùng câu hỏi|hóng|ké|chấm|ai biết|mình cũng|em cũng)\b",
    r"\b(?:đúng rồi|không nha|không nhé|có nha|được nha|được nhé|có nhé|đây nha|đây nhé)\b",
)]
NEGATED = re.compile(r"\b(?:không|ko|khum|chẳng|chưa|đừng|chả)\s+(?:rất\s+|quá\s+)?([\w]+)(?:\s+([\w]+))?", re.I)
EXCLAIM = re.compile(r"[!?]{2,}")


def accent_fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
                   if unicodedata.category(c) != "Mn")


def relation_features(texts, parents):
    result = []
    for text, parent in zip(texts, parents, strict=True):
        words = set(TOKEN.findall(accent_fold(text)))
        parent_words = set(TOKEN.findall(accent_fold(parent)))
        shared = len(words & parent_words)
        result.append([
            shared / max(1, len(words)), shared / max(1, len(words | parent_words)), "?" in parent,
            "?" in parent and "?" in text, "[URL]" in text, len(words) <= 3,
            bool(EXCLAIM.search(text)), len(words) >= 20,
        ])
    return np.array(result, dtype=np.float32)


def side_features(texts, parents, target, context):
    old = cue_matrix(texts, target if target != "comment_role" else "sentiment")
    if target == "comment_role":
        pragmatics = [[bool(pattern.search(t)) for pattern in ROLE_PATTERNS] for t in texts]
        old = np.column_stack((cues([{"text_basic": t} for t in texts]), pragmatics))
    elif target == "sentiment":
        negated = [[bool(NEGATED.search(t)), "?" in t, bool(EXCLAIM.search(t))] for t in texts]
        old = np.column_stack((old, cues([{"text_basic": t} for t in texts]), negated))
    if context:
        old = np.column_stack((old, relation_features(texts, parents)))
    return old.astype(np.float32)


def supervised_weights(X, y, strength):
    """Shrink within-class token rates, then weight by their spread across classes."""
    binary = X.copy()
    binary.eliminate_zeros()
    binary.data[:] = 1.
    overall = (np.asarray(binary.sum(axis=0)).ravel() + 1.) / (len(y) + 2.)
    rates = np.stack([
        (np.asarray(binary[y == label].sum(axis=0)).ravel() + 18. * overall) / ((y == label).sum() + 18.)
        for label in sorted(set(y))
    ])
    spread = np.ptp(rates, axis=0)
    return (.55 + np.clip(5. * spread, 0., 2.45)) ** strength


class OvernightFeatures:
    def __init__(self, params, target, dictionary):
        self.params, self.target = params, target
        self.base = TextFeatures(params["lexical"], target, dictionary)
        self.parent = TextFeatures(representation(word_tokens="v5", seed_norm=True), target, dictionary)
        self.weights = None

    def split(self, documents):
        texts, parents = zip(*documents, strict=True)
        return [anonymize(t) for t in texts], [anonymize(t) for t in parents]

    def lexical_texts(self, texts):
        if self.params["accent"]:
            return [accent_fold(t) for t in texts]
        if self.params["negation"]:
            return [t + " " + " ".join("neg_" + "_".join(p for p in m.groups() if p)
                                     for m in NEGATED.finditer(t)) for t in texts]
        return texts

    def assemble(self, X, P, texts, parents):
        blocks = [X]
        weight = self.params["cues"]
        if weight:
            side = side_features(texts, parents, self.target, self.params["context"] != "none")
            blocks.append(sparse.csr_matrix(side * weight))
        if P is not None:
            blocks.append(P * .3)
        return sparse.hstack(blocks, format="csr")

    def fit_transform(self, documents, y):
        texts, parents = self.split(documents)
        X = self.base.fit_transform(self.lexical_texts(texts), y)
        P = self.parent.fit_transform(parents, y) if self.params["context"] == "lexical" else None
        X = self.assemble(X, P, texts, parents)
        if self.params["supervised"]:
            self.weights = supervised_weights(X, y, self.params["supervised"])
            X = X.multiply(self.weights).tocsr()
        return X

    def transform(self, documents):
        texts, parents = self.split(documents)
        X = self.base.transform(self.lexical_texts(texts))
        P = self.parent.transform(parents) if self.params["context"] == "lexical" else None
        X = self.assemble(X, P, texts, parents)
        return X.multiply(self.weights).tocsr() if self.weights is not None else X


def hierarchy_labels(kind, y):
    if kind == "emotion":
        return np.where(y == "neutral", "neutral", "emotional")
    if kind == "role":
        return np.where(np.isin(y, ("answer", "follow_up_question")), "question_answer", "other")
    return np.where(np.isin(y, ("academic_affairs", "study")), "education",
                    np.where(y == "buying_selling", "market", "community"))


def fit_distributions(X, y, groups, extra, config):
    params = config["model"]
    if config["hierarchy"] == "none":
        return fit_nb(X, y, groups, extra, params), None
    coarse = hierarchy_labels(config["hierarchy"], y)
    gate = fit_nb(X, coarse, groups, extra, params)
    branches = {}
    for key in gate.classes_:
        mask = coarse == key
        leaves = np.unique(y[mask])
        model = fit_nb(X[mask], y[mask], groups[mask], extra[mask], params) if len(leaves) > 1 else None
        branches[key] = leaves, model
    return gate, branches


def nb_scores(fitted, X, labels):
    gate, branches = fitted
    base = gate.predict_log_proba(X)
    if branches is None:
        return base
    scores = np.empty((X.shape[0], len(labels)))
    for idx, key in enumerate(gate.classes_):
        leaves, branch = branches[key]
        conditional = branch.predict_log_proba(X) if branch is not None else np.zeros((X.shape[0], 1))
        scores[:, np.searchsorted(labels, leaves)] = base[:, [idx]] + conditional
    return scores


def knn_scores(index, distances, y, groups, extra, labels, config):
    k = config["k"]
    ix, distance = index[:, :k], distances[:, :k]
    sim = np.clip(1. - distance, 0., 1.)
    votes = {"power": sim ** 2, "inverse": 1. / (.05 + distance), "soft": np.exp(-6. * distance)}[config["vote"]]
    votes = np.where(sim > 1.e-6, votes, 0.)
    weights = group_weights(y, groups, config["group_power"])
    weights[extra] *= config["synthetic_weight"]
    base = Counter(y[~extra])
    scores = np.column_stack([
        (votes * weights[ix] * (y[ix] == label)).sum(axis=1) * (len(y) / base[label]) ** config["balance"]
        for label in labels
    ])
    # Weak real prior produces a defined answer for a query with zero overlap.
    scores += .015 * np.array([base[label] / len(y[~extra]) for label in labels])
    return np.log(scores)


class OvernightModel:
    def __init__(self, feature, algorithm, config, target, dictionary, labels):
        self.features = OvernightFeatures(feature, target, dictionary)
        self.algorithm = algorithm
        self.config = config
        self.labels = np.array(sorted(labels))
        self.offset = np.zeros(len(self.labels))

    def fit(self, documents, y, groups, extra):
        X = self.features.fit_transform(documents, y)
        if self.algorithm == "naive_bayes":
            self.nb = fit_distributions(X, y, groups, extra, self.config)
        else:
            self.X, self.y, self.groups, self.extra = X, y, groups, extra
        return self

    def scores(self, documents):
        H = self.features.transform(documents)
        if self.algorithm == "naive_bayes":
            return nb_scores(self.nb, H, self.labels)
        k = self.config["k"]
        index, distance = neighbors(self.X, H, self.groups, "cosine", self.config["diverse"], size=k)
        return knn_scores(index, distance, self.y, self.groups, self.extra, self.labels, self.config)

    def predict(self, texts, parents=None):
        if parents is None:
            parents = [""] * len(texts)
        scores = self.scores(list(zip(texts, parents, strict=True)))
        return self.labels[(scores + self.offset).argmax(axis=1)]
