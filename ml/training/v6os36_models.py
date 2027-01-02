"""Independent estimators. Duplicates affect classifier fitting only, never feature fitting."""

import re

import numpy as np
from scipy import sparse as sp
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.tree import DecisionTreeClassifier

from ml.training.v6os36_roster import POST, SPECS
from ml.training.v6regroup_models import inference_rows
from ml.training.v6sem_core import Predictor
from ml.training.v6tri_core import Binary, combine
from ml.training.v6tri_robust import robust

SEED = 20270107
TREES = ("decision_tree", "random_forest")
POST_FROZEN = {"knn": dict(view="scope", size=11), "svm": dict(view="local", size=0.7)}


def configs(t, m):
    if t == POST:
        if m in POST_FROZEN:
            return [POST_FROZEN[m]]
        sizes = {
            "naive_bayes": [2, 4, 7],
            "logistic_regression": [1.0, 5.0, 20.0],
            "decision_tree": [4, 7],
            "random_forest": [4, 9],
        }
        return [
            dict(view=v, size=k)
            for v in ("scope", "local", "pragmatic", "texture")
            for k in sizes[m]
        ]
    return [
        dict(param=k, power=w, two=False)
        for k, w in (
            [(0, 0.25), (1, 0.5), (2, 0.5)] if m == "knn" else [(0, 0.25), (1, 0.5)]
        )
    ]


def eligible(t, r):
    return SPECS[t]["target"] != "sentiment" or r["eligible"]


def duplicate_indices(t, y):
    """Extra copy for a post Positive, or each class below uniform share, capped at plurality."""
    labs = SPECS[t]["labels"]
    n = np.bincount(y, minlength=len(labs))
    assert len(n) == len(labs) and min(n) > 0
    extra = []
    for i, label in enumerate(labs):
        minority = label == "positive" if t == POST else n[i] * len(labs) < len(y)
        if minority:
            ix = np.flatnonzero(y == i)
            size = min(len(ix), int(max(n) - n[i]))
            if size < len(ix):
                ix = np.sort(
                    np.random.default_rng(SEED + i).choice(ix, size, replace=False)
                )
            extra.extend(ix)
    ix = np.r_[np.arange(len(y)), np.asarray(extra, dtype=int)]
    assert np.bincount(ix).max() <= 2 and np.bincount(y[ix]).max() == max(n)
    return ix


def post_view(rs):
    return robust(inference_rows(rs), None)


class PostModel:
    def __init__(self, m, c):
        self.model = m
        self.c = c

    def fit(self, x, idx, y):
        m, c = self.model, self.c
        s = c["size"]
        self.heads = {}
        for i in (2, 0):
            arr = x[i][c["view"]][idx]
            z = (y[idx] == i).astype(int)
            assert set(z) == {0, 1}
            if m in ("naive_bayes", "svm", "knn"):
                self.heads[i] = Binary(
                    m,
                    dict(
                        power=0.25,
                        param=s,
                        distance=1,
                        kernel="linear",
                        alpha=0.5 if s == 4 else 1.0,
                    ),
                ).fit(arr, z)
            else:
                if m == "logistic_regression":
                    est = LogisticRegression(C=s, max_iter=1000)
                elif m == "decision_tree":
                    est = DecisionTreeClassifier(
                        max_depth=s,
                        min_samples_leaf=8 if s == 4 else 4,
                        random_state=SEED,
                    )
                elif m == "random_forest":
                    est = RandomForestClassifier(
                        n_estimators=128,
                        max_depth=s,
                        min_samples_leaf=3 if s == 4 else 2,
                        random_state=SEED,
                        n_jobs=1,
                    )
                else:
                    raise ValueError(m)
                w = np.bincount(z).astype(float)[z] ** (-0.25)
                self.heads[i] = est.fit(arr, z, sample_weight=w / w.mean())
        return self

    def predict(self, x):
        return combine(*(self.heads[i].predict(x[i][self.c["view"]]) for i in (2, 0)))


# No parent target, ID, eligibility or group is exposed to the classifiers.
SHAPE = tuple(
    re.compile(p, re.I)
    for p in (
        r"\?|(?:^|\s)(?:sao|vậy ạ|được k|hả|bao nhiêu|như nào|à bạn|thế nào|ở đâu|xin hỏi|gì ạ)\b",
        r"c[ảáa]m\s*[oơ]n|tks|thanks?|đa tạ",
        r"\b(?:mình|tui|em|tớ|tôi|anh|chị|ad)\b",
        r"\b(?:có|không|đúng|ko|vâng|được|rồi|chưa|phải|nên|nhớ|thử|vào|lên|bạn cứ)\b",
        r"(?:haha|hihi|kkk|:v|=+\)|😂|🤣|😆|🥲)",
        r"\b(?:ké|hóng|chấm|up|xin với|cũng vậy|xin info)\b",
        r"\b(?:inbox|ib|nhắn tin|nhắn mình|zalo|check tin|liên hệ|chấm com)\b",
        r"\b(?:pass|bán|cho thuê|mình nhận|tuyển|việc làm|ưu đãi|lương|giảm giá|cọc|chốt|freeship|dịch vụ|tư vấn|khóa học)\b",
        r"(?:\d[\d.,]*\s*(?:k\b|triệu|tr\b|đ\b|vnd)|\[phone\]|\[url\])",
        r"\b(?:cần mua|tìm mua|cần tìm|mua ở đâu|xin review|cần thuê|muốn mua|tìm chỗ)\b",
        r"\b(?:học hộ|học giúp|học giùm|điểm danh|làm hộ|làm thuê|thi hộ|đi thay|đi hộ)\b",
        r"\b(?:văn phòng|phòng đào tạo|học phí|đăng ký|tín chỉ|đăng kí|lịch thi|miễn giảm|thủ tục|giấy tờ|tốt nghiệp)\b",
        r"\b(?:tài liệu|ôn thi|đề thi|giảng viên|học lại|thầy|cô|môn|bài tập|giáo trình)\b",
        r"\b(?:sự kiện|clb|câu lạc bộ|tình nguyện|hội thảo|tham gia|hội trại|workshop)\b",
    )
)


def shape(text):
    return [int(bool(p.search(text))) for p in SHAPE] + [
        int(len(text) < 10),
        int(len(text) > 100),
        int(text.count("!") > 0),
    ]


def inputs(rs):
    return [
        {
            k: r[k]
            for k in (
                "text",
                "parent_text",
                "cue",
                "fixed",
                "e",
                "par",
                "top",
                "sem",
                "logit",
                "parent_logits",
                "vi",
            )
        }
        for r in rs
    ]


def dense(a, k):
    return np.stack([r[k] for r in a]).astype("f")


class TextFeatures:
    def __init__(self, t):
        self.t = t
        self.comment = SPECS[t]["entity"] == "comment"

    def lexical(self, a):
        return sp.hstack(
            [vec.transform([r[k] for r in a]) * scale for k, vec, scale in self.blocks],
            format="csr",
        )

    def fit(self, a, y):
        self.blocks = []
        for key, analyzer, ngram, limit, scale in [
            ("text", "word", (1, 2), 14000, 1.0),
            ("text", "char_wb", (3, 5), 16000, 0.8),
            ("parent_text", "word", (1, 2), 6000, 0.30),
        ]:
            if key == "parent_text" and not self.comment:
                continue
            vec = TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=ngram,
                max_features=limit,
                sublinear_tf=True,
                min_df=2,
                dtype=np.float32,
                token_pattern=r"(?u)\b\w+\b" if analyzer == "word" else None,
            )
            vec.fit([r[key] for r in a])
            self.blocks.append((key, vec, scale))
        self.mean = {k: dense(a, k).mean(0) for k in ("e", "par", "sem")}
        self.sd = dense(a, "sem").std(0).clip(1e-4)
        self.vi = np.stack([r["vi"][1536:] for r in a]).mean(0)
        self.keep = np.argsort(np.nan_to_num(chi2(self.lexical(a), y)[0]))[-180:]
        return self

    def transform(self, a):
        t = self.t
        lex = self.lexical(a)
        sem = ((dense(a, "sem") - self.mean["sem"]) / self.sd).clip(-4, 4)
        e = normalize(dense(a, "e") - self.mean["e"])
        cues = np.array([shape(r["text"]) for r in a], "f")
        blocks = [normalize(cues) * 0.52, e * 0.95]
        trees = [lex[:, self.keep].toarray(), cues]
        if self.comment:
            parent = np.array([shape(r["parent_text"]) for r in a], "f")
            sim = (dense(a, "e") * dense(a, "par")).sum(1, keepdims=True)
            trees.extend([parent, sim])
            blocks.extend(
                [
                    normalize(parent) * 0.26,
                    normalize(dense(a, "par") - self.mean["par"]) * 0.30,
                ]
            )
        if t == "post_topic":
            top = dense(a, "top")
            trees.append(top)
            blocks.append(normalize(top) * 0.78)
        if t == "comment_sentiment":
            logits = softmax(dense(a, "logit") / 2, axis=1)
            par = softmax(dense(a, "parent_logits") / 2, axis=1)
            vi = normalize(np.stack([r["vi"][1536:] for r in a]) - self.vi)
            cues = np.column_stack([dense(a, "cue"), dense(a, "fixed")])
            trees.extend([cues, sem, logits, par])
            blocks.extend(
                [
                    normalize(cues) * 0.85,
                    normalize(sem) * 0.4,
                    logits * 0.72,
                    par * 0.16,
                    vi * 0.5,
                ]
            )
        else:
            trees.append(e[:, ::12])
        z = np.column_stack(blocks).astype("f")
        tree = np.column_stack(trees).astype("f")
        nb = sp.hstack(
            [lex, sp.csr_matrix(np.maximum(z, 0)), sp.csr_matrix(np.maximum(-z, 0))],
            format="csr",
        )
        linear = sp.hstack([lex, sp.csr_matrix(z)], format="csr")
        assert np.isfinite(z).all() and np.isfinite(tree).all() and nb.min() >= 0
        return dict(tree=tree, nb=nb, linear=linear, knn=(lex, z))


def view(m):
    return (
        "tree" if m in TREES else {"naive_bayes": "nb", "knn": "knn"}.get(m, "linear")
    )


def unit(block):
    x, z = block
    n = np.sqrt(x.multiply(x).sum(1).A1 + np.einsum("ij,ij->i", z, z)).clip(1e-8)
    return x.multiply(1 / n[:, None]).tocsr(), z / n[:, None]


def similarity(query, bank):
    x, z = unit(query)
    a, b = unit(bank)
    return ((x @ a.T).toarray() + z @ b.T).clip(-1.0, 1.0)


class Neighbors:
    """Compute similarities once per unique row. Duplicates still occupy k slots."""

    def fit(self, x, idx, y, c):
        self.x = x
        self.idx = idx
        self.cfg = c
        self.labels = y[idx]
        self.weight = np.bincount(self.labels).astype(float) ** -c["power"]
        return self

    def vote(self, s):
        k = [11, 5, 23][self.cfg["param"]]
        answers = []
        for start in range(0, len(s), 256):
            d = 1 - s[start : start + 256, self.idx]
            bound = np.partition(d, k - 1, axis=1)[:, [k - 1]]
            wt = (d <= bound + 1e-7) / (0.035 + d)
            answers.append(
                ((wt @ np.eye(len(self.weight))[self.labels]) * self.weight).argmax(1)
            )
        return np.concatenate(answers)

    def predict(self, x):
        return self.vote(similarity(x, self.x))


def train(t, m, c, block, idx, y):
    if t == POST:
        return PostModel(m, c).fit(block, idx, y)
    x = block[view(m)]
    if m == "knn":
        return Neighbors().fit(x, idx, y, c)
    return Predictor(m, c).fit(x[idx], y[idx], np.ones(len(idx)))


def infer(t, m, est, block, sim=None):
    if t == POST:
        return est.predict(block)
    if m == "knn" and sim is not None:
        return est.vote(sim)
    return est.predict(block[view(m)]).astype(int)
