"""Fold-local Vietnamese text features and NB/KNN for V5."""

from collections import Counter
from itertools import islice
import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB

from ml.preprocessing.feature_pipeline import WORD_PATTERN
from ml.preprocessing.text import anonymize, normalize
from ml.training.v5_focus_cues import emotional_signals


def expressions(*patterns):
    return [re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)", re.I) for pattern in patterns]


SENTIMENT = expressions(
    r"cảm ơn|cám ơn|đa tạ|thank(?:s| you)|tks|thks|iu|yêu",
    r"chúc mừng|vui|tự hào|hạnh phúc|biết ơn|trân trọng|đáng yêu|may mắn",
    r"xuất sắc|xịn|đỉnh|tuyệt|quá hay|quá đẹp|siêu thích|ưng|hài lòng|uy tín",
    r"bực|chán|ghét|tiếc|buồn|thất vọng|khó chịu|bức xúc|mệt|ức chế|stress",
    r"lừa đảo|vô lý|vô trách nhiệm|quá tệ|tệ|tồi|chán đời|kinh khủng|bó tay",
    r"không hiểu nổi|chịu không nổi|không chấp nhận|quá đáng|chán thật",
    r"xin hỏi|cho hỏi|ai biết|mọi người ơi|có ai|như thế nào|ở đâu|bao giờ|làm sao|được không|vậy ạ",
    r"xin phép|xin review|xin tư vấn|cho mình xin|cho em xin|xin inf(?:o)?",
    r"không|chưa|chẳng|đừng|đéo",
)
TOPIC = expressions(
    r"phòng đào tạo|học phí|đăng ký học phần|đăng ký môn|bảo lưu|rút môn|thời khóa biểu|tốt nghiệp|tín chỉ",
    r"đề thi|bài tập|giải bài|tutorial|giáo trình|đồ án|tài liệu|ôn tập|đề cương",
    r"pass|thanh lý|bán|mua|sang nhượng|giá tiền|giá rẻ|đặt hàng|còn hàng|trao đổi",
    r"phòng trọ|ký túc xá|xe buýt|ăn uống|mất đồ|nhặt được|đi lại|ở ghép|chỗ ở",
    r"sự kiện|hội thảo|workshop|cuộc thi|tuyển thành viên|câu lạc bộ|hội trại|giao lưu",
    r"tuyển dụng|việc làm|thực tập|ứng tuyển|thông báo|khảo sát",
)


def cue_matrix(texts, kind):
    patterns = SENTIMENT if kind == "sentiment" else TOPIC
    pattern_hits = [[bool(p.search(t)) for p in patterns] for t in texts]
    shape = [[t.count("?") > 0, t.count("!") > 0, len(t) < 24, len(t) > 140,
              "[IMAGE]" in t, "[PHONE]" in t, "[URL]" in t] for t in texts]
    if kind == "topic":
        return np.column_stack((pattern_hits, shape)).astype(np.float32)
    extra = [[hit[0] and question[0], hit[0] and hit[6], hit[6] and not any(hit[1:6])]
             for hit, question in zip(pattern_hits, shape, strict=True)]
    old = emotional_signals([{"text_basic": t} for t in texts])
    return np.column_stack((old, pattern_hits, shape, extra)).astype(np.float32)


class TextFeatures:
    def __init__(self, config, target, dictionary):
        self.config = config
        self.target = target
        self.dictionary = dictionary
        self.blocks = []
        self.selector = None
        self.reducer = None

    def texts(self, texts):
        if self.config["seed_norm"]:
            return [normalize(text, self.dictionary)[0] for text in texts]
        return [anonymize(text) for text in texts]

    def fit_transform(self, raw, y):
        config = self.config
        texts = self.texts(raw)
        blocks = []
        for analyzer, ngrams, weight, limit in (
            ("word", config["word"], 1., 26000), ("char", config["char"], config["char_weight"], 33000)
        ):
            if ngrams is None:
                continue
            word_pattern = WORD_PATTERN if config.get("word_tokens") == "v5" else r"(?u)\b\w+\b"
            params = {"token_pattern": word_pattern} if analyzer == "word" else {}
            vec = TfidfVectorizer(analyzer=analyzer, ngram_range=tuple(ngrams), min_df=config["min_df"],
                                  max_features=limit, sublinear_tf=True, dtype=np.float32, **params)
            blocks.append(vec.fit_transform(texts) * weight)
            self.blocks.append((vec, weight))
        X = self.stack(blocks, texts)
        rank = config.get("select", 0)
        if 0 < rank < X.shape[1]:
            self.selector = SelectKBest(chi2, k=rank)
            X = self.selector.fit_transform(X, y)
        rank = config.get("svd", 0)
        if rank:
            self.reducer = TruncatedSVD(n_components=min(rank, min(X.shape) - 1), n_iter=5, random_state=42)
            X = self.reducer.fit_transform(X)
        return X

    def stack(self, blocks, texts):
        if self.config["cue"]:
            if self.config.get("cue_set") == "v5":
                cues = emotional_signals([{"text_basic": text} for text in texts])
            else:
                cues = cue_matrix(texts, self.target)
            blocks.append(sparse.csr_matrix(cues.astype(np.float32) * self.config["cue"]))
        return sparse.hstack(blocks, format="csr")

    def transform(self, raw):
        texts = self.texts(raw)
        X = self.stack([vec.transform(texts) * weight for vec, weight in self.blocks], texts)
        if self.selector is not None:
            X = self.selector.transform(X)
        if self.reducer is not None:
            X = self.reducer.transform(X)
        return X


def group_weights(y, groups, power):
    counts = Counter(zip(y, groups))
    return np.array([counts[label, group] ** -power for label, group in zip(y, groups, strict=True)])


def fit_nb(X, y, groups, extra, config):
    estimator_type = {"multi": MultinomialNB, "complement": ComplementNB, "bernoulli": BernoulliNB}[config["variant"]]
    fit_prior = config["prior"]
    weights = group_weights(y, groups, config["group_power"])
    weights[extra] *= config["synthetic_weight"]

    def fit(matrix, labels, initial_weight):
        sample_weight = initial_weight.copy()
        _, inverse = np.unique(labels, return_inverse=True)
        totals = np.bincount(inverse, weights=sample_weight)
        sample_weight *= (np.mean(totals) / totals[inverse]) ** config["balance"]
        args = {"alpha": config["alpha"], "fit_prior": fit_prior}
        if estimator_type is BernoulliNB:
            args["binarize"] = 0.
        return estimator_type(**args).fit(matrix, labels, sample_weight=sample_weight)

    if config.get("hierarchy"):
        emo = y != "neutral"
        gate = fit(X, np.where(emo, "emotional", "neutral"), weights)
        polarity = fit(X[emo], y[emo], weights[emo])
        return gate, polarity
    return fit(X, y, weights)


def nb_predict(model, X):
    if isinstance(model, tuple):
        gate, polarity = model
        gate_p = gate.predict_proba(X)
        polarity_p = polarity.predict_proba(X) * gate_p[:, [0]]
        classes = np.array(["negative", "neutral", "positive"])
        scores = np.column_stack((polarity_p[:, 0], gate_p[:, 1], polarity_p[:, 1]))
        return classes[scores.argmax(axis=1)]
    return model.predict(X)


def unique_neighbors(order, groups, size):
    seen = set()
    for index in order:
        group = groups[index]
        if group in seen:
            continue
        seen.add(group)
        yield index
        if len(seen) == size:
            return


def neighbors(X, H, groups, metric, diverse, size=31):
    """Compute one exact ranking per fold/metric. Reuse it across vote settings."""
    width = min(size, len(set(groups)) if diverse else X.shape[0])
    indices, distances = [], []
    for start in range(0, H.shape[0], 128):
        query = H[start:start + 128]
        if metric == "cosine":
            distance = 1. - cosine_similarity(query, X)
            np.clip(distance, 0., 2., out=distance)
        else:
            distance = euclidean_distances(query, X)
        ordered = np.argsort(distance, axis=1, kind="stable")
        if diverse:
            chosen = np.array([list(islice(unique_neighbors(row, groups, width), width)) for row in ordered])
        else:
            chosen = ordered[:, :width].copy()
        indices.append(chosen)
        distances.append(np.take_along_axis(distance, chosen, axis=1))
    return np.concatenate(indices), np.concatenate(distances)


def vote(index, distances, y, groups, extra, labels, config):
    k = config["k"]
    index, distances = index[:, :k], distances[:, :k]
    rank_labels = y[index]
    if config["vote"] == "uniform":
        weights = np.ones_like(distances)
    elif config["vote"] == "soft":
        weights = np.exp(-6. * (distances - distances[:, :1]))
    else:
        # Softened inverse distance lets more than the exact duplicate contribute.
        weights = 1. / (distances + .05)
    if config["metric"] == "cosine":
        weights = np.where(distances < .999999, weights, 0.)
    row_weight = group_weights(y, groups, config["group_power"])
    row_weight[extra] *= config["synthetic_weight"]
    real_counts = Counter(y[~extra])
    scores = np.column_stack([
        (weights * row_weight[index] * (rank_labels == label)).sum(axis=1)
        * (len(y) / real_counts[label]) ** config["balance"] for label in labels
    ])
    prior = max(labels, key=real_counts.__getitem__)
    return np.where(scores.max(axis=1) > 0, np.asarray(labels)[scores.argmax(axis=1)], prior)


class FocusModel:
    """Standalone joblib artifact with text-only inference on raw or masked strings."""

    def __init__(self, features, algorithm, config, labels):
        self.features = features
        self.algorithm = algorithm
        self.config = config
        self.labels = tuple(sorted(labels))

    def fit_matrix(self, X, y, groups, extra):
        if self.algorithm == "naive_bayes":
            self.model = fit_nb(X, y, groups, extra, self.config)
        else:
            self.X, self.y, self.groups, self.extra = X, y, groups, extra

    def predict(self, texts):
        H = self.features.transform(texts)
        if self.algorithm == "naive_bayes":
            return nb_predict(self.model, H)
        index, distances = neighbors(self.X, H, self.groups, self.config["metric"], self.config["diverse"],
                                     size=self.config["k"])
        return vote(index, distances, self.y, self.groups, self.extra, self.labels, self.config)


def representation(**updates):
    return {"word": [1, 2], "char": None, "char_weight": .6, "cue": 0.,
            "seed_norm": False, "min_df": 2, "select": 0, "svd": 0, **updates}
