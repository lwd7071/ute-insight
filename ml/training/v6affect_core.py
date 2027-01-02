"""Fold-local features for classic classifiers, using frozen Vietnamese affect representations."""

import json
import re

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ml.training.v6affect_encode import (
    CACHE_WRITER_SHA,
    HASHES,
    D,
    check,
    digest,
    text_hash,
)
from ml.training.v6sem_core import (
    Blocks,
    Predictor,
    cat,
    data,
    getfolds,
    pair,
    sparse,
    split,
)
from ml.training.v6sem_encode import D as SEM
from ml.training.v6sem_encode import P as REPORT
from ml.training.v6sem_evidence import GroupEvidence

POST = "post_sentiment"
COMMENT = "comment_sentiment"
TASKS = {
    POST: [
        "naive_bayes",
        "knn",
        "logistic_regression",
        "svm",
        "decision_tree",
        "random_forest",
    ],
    COMMENT: ["knn", "decision_tree"],
}
LABELS = ["negative", "neutral", "positive"]
TREES = {"decision_tree", "random_forest"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def previous(p):
    assert digest(p) == read(REPORT / "checksums.json")[p.as_posix()]
    return p


def domain(t):
    """Fixed text-only cues, no gold eligibility, spam, topic or parent labels."""
    s = re.sub(r"\s+", " ", t.lower().strip())

    def contains(p):
        return int(bool(re.search(p, s)))

    thanks = contains(r"c[ảáa]m+\s*[oơ]n|thanks?|tks|tri ân|biết ơn|đa tạ")
    question = contains(
        r"\?|cho (?:em|mình|tui|e) hỏi|xin hỏi|cho hỏi|có ai|có bạn nào|thế nào|làm sao|được kh[oô]ng|xin (?:in4|thông tin|review)|nhờ mọi người"
    )
    demand = contains(
        r"\b(?:cần|xin|tìm|nhặt được|giúp|hỗ trợ|mua|đánh rơi|mất đồ|để quên|có ai|ai biết)\b"
    )
    commercial = contains(
        r"\b(?:pass|bán|cho thuê|giảm giá|sale|tuyển dụng|thu nhập|tuyển nhân viên|liên hệ|ib|inbox|đăng ký ngay|chốt đơn|ưu đãi|giá rẻ|lương|sỉ lẻ|freeship|đặt hàng|mua ngay)\b|\[phone\]|\d+\s*(?:k\b|đ\b|triệu|vnd)"
    )
    appreciation = contains(
        r"chân thành|kính (?:yêu|trọng)|tận tâm|biết ơn|tri ân|cảm kích|nhiệt tình|yêu quý|tận tụy|tận tình|cảm động|cảm ơn (?:thầy|cô|vì|người)|cảm ơn .*đã "
    )
    joy = contains(
        r"\b(?:vui|zui|tự hào|mừng|hạnh phúc|hào hứng|phấn khích|háo hức|sung sướng|thở phào|nhẹ nhõm|may quá|hài lòng|chúc mừng|cố lên|cố gắng lên|xuất sắc|yêu đời|thành công rồi|đạt giải|đậu rồi|qua môn rồi|tìm được rồi|đã nhận lại|nhận được học bổng|tin vui)\b"
    )
    praise = contains(
        r"\b(?:đáng yêu|dễ thương|cute|xịn|đỉnh|tuyệt|quá hay|quá đẹp|iu|ngon|khen|hết nước chấm|ngưỡng mộ|xinh|mê quá|ý nghĩa|tuyệt vời|quá giỏi|tốt quá|thích quá|rất tốt|rất hay|quá đã|xuất sắc)\b|[🥳😍🥰😘❤💖💗🫶👏🎉🤩]"
    )
    neg = contains(
        r"buồn|thất vọng|khóc|quá tệ|quá đáng|lo quá|lo lắng|hoang mang|lo sợ|sợ quá|bức xúc|ức chế|bực|khổ quá|chán|mệt|áp lực|hối hận|tồi tệ|tiêu rồi|cứu|huhu|[😠😡😢😭😞]"
    )
    low = int(
        not re.sub(
            r"\[[^\]]+\]|(?:^|\s)(?:up|hóng|ib|chấm|ké|xin giá|inbox)\b|\W|\d|_", "", s
        )
    )
    strong = int(bool(appreciation or joy or praise))
    return np.array(
        [
            thanks,
            question,
            demand,
            commercial,
            appreciation,
            joy,
            praise,
            neg,
            strong,
            strong * (1 - commercial),
            strong * (1 - neg),
            thanks * (1 - strong) * max(demand, question),
            low,
            len(s) < 8,
            len(s) > 145,
            contains(r"!|[😂🤣😆]"),
            contains(
                r"\b(?:không|chẳng|chưa|ko|khum)\s+(?:thích|hay|tốt|đẹp|ngon|vui|hài lòng)"
            ),
        ],
        dtype="f",
    )


def dataset(part):
    check(part)
    previous(SEM / (part + ".npy"))
    previous(SEM / "anchors.npy")
    base = data(part)
    rs = base["post"] + base["comment"]
    ref = read(D / (part + ".json"))
    p = D / (part + ".npz")
    assert ref["files"] == HASHES and ref["script"] == CACHE_WRITER_SHA
    assert digest(p) == ref["sha256"] and ref["text_hash"] == text_hash(
        [r["text"] for r in rs]
    )
    with np.load(p, allow_pickle=False) as z:
        x = z["features"]
        extra = z["parts"]
    assert len(rs) == len(x) == len(extra) == ref["n"]
    assert len(set(r["id"] for r in rs)) == len(rs)
    parents = {r["post"]: i for i, r in enumerate(base["post"])}
    for i, r in enumerate(rs):
        r.update(
            vi=x[i, :-3],
            logit=x[i, -3:],
            parts=extra[i],
            parent_logits=x[parents[r["post"]], -3:],
            fixed=domain(r["text"]),
        )
    return base


def folds(tr, t):
    fix, alt, seed = getfolds(tr, t)
    prior = read(previous(SEM / "cv" / ("local_" + t + ".json")))
    assert (
        fix.tolist() == prior["old_fold"]
        and alt.tolist() == prior["alt_fold"]
        and seed == prior["alt_seed"]
    )
    return (fix, alt), seed


def blocks_for(rs):
    raw = np.stack([r["vi"] for r in rs])
    scores = np.stack([r["logit"] for r in rs])
    parts = np.stack([r["parts"] for r in rs])
    dom = np.stack([r["fixed"] for r in rs])
    prob = softmax(scores / 2, axis=1)
    margins = scores[:, :2] - scores[:, 2:]
    hints = np.column_stack(
        [
            prob,
            margins / 8,
            parts / 8,
            prob[:, 1] * (1 - dom[:, 3]),
            prob[:, 1] * dom[:, 8],
            prob[:, 0] * dom[:, 7],
            prob[:, 1] * (1 - dom[:, 11]),
        ]
    ).astype("f")
    return raw, hints, dom, prob


class Features:
    def __init__(self, t):
        self.t = t
        self.base = Blocks(t)

    def fit(self, rs):
        assert all(r["eligible"] for r in rs)
        self.base.fit(rs)
        self.char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
            max_features=30000,
            dtype=np.float32,
        ).fit([r["text"] for r in rs])
        raw, hints, _, _ = blocks_for(rs)
        self.mu = raw.mean(0)
        self.hist = hints.mean(0)
        self.dev = hints.std(0).clip(0.08)
        self.ev = GroupEvidence(self.t)
        y = np.array([r["sentiment"] for r in rs])
        g = np.array([r["g"] for r in rs])
        emb = normalize(raw[:, 1536:] - self.mu[1536:])
        self.ev.bank = [(g[y == l], emb[y == l]) for l in LABELS]
        return self

    def transform(self, rs):
        w, e, parent, sem, cue, small = self.base.transform(rs)
        ch = self.char.transform([r["text"] for r in rs])
        raw, hints, dom, prob = blocks_for(rs)
        cls, mean, mid = [normalize(z) for z in np.split(raw - self.mu, 3, axis=1)]
        evidence = self.ev.evidence(rs, mid)
        local = ((hints - self.hist) / self.dev).clip(-4, 4)
        par = softmax(np.stack([r["parent_logits"] for r in rs]) / 2, axis=1)
        return dict(
            w=w,
            ch=ch,
            e=e,
            parent=parent,
            sem=sem,
            cue=cue,
            small=small,
            dom=dom,
            cls=cls,
            mean=mean,
            mid=mid,
            hints=hints,
            local=local,
            prob=prob,
            par=par,
            ev=evidence,
        )


def design(b, m, mode):
    if m in TREES:
        lex = ["dom", "cue"]
        hist = ["hints", "ev"]
        keys = {
            "control": lex + ["small", "sem"],
            "matched": lex + ["small", "sem"] + hist,
            "scores": ["hints", "dom"],
            "signals": lex + ["hints"],
            "evidence": lex + hist,
            "context": lex + hist + ["par"],
            "compact": ["dom", "prob"],
            "embedding": lex + ["hints", "mid"],
        }[mode]
        return np.column_stack([b[k][:, ::12] if k == "mid" else b[k] for k in keys])
    # All dense blocks are row normalized. Split positive/negative channels for NB.
    weights = {
        "control": dict(w=0.65, ch=0.65, cue=0.82, dom=0.5, e=0.7, sem=0.32),
        "cls": dict(cls=1),
        "mean": dict(mean=1),
        "mid": dict(mid=1),
        "scores": dict(prob=0.9, local=0.55, cue=0.85, dom=0.7),
        "context": dict(
            w=0.5,
            ch=0.65,
            cue=0.85,
            dom=0.45,
            mid=0.7,
            mean=0.45,
            prob=0.4,
            parent=0.28,
            par=0.18,
        ),
        "focus": dict(ch=0.65, cue=1, dom=0.65, mid=0.48, prob=0.37, local=0.25),
        "evidence": dict(
            w=0.65, ch=0.65, cue=0.75, dom=0.4, e=0.6, mid=0.62, prob=0.42, ev=0.65
        ),
        "fusion": dict(
            w=0.7, ch=0.65, e=0.7, mean=0.6, mid=0.7, prob=0.35, cue=0.65, dom=0.35
        ),
        "semantic": dict(mid=0.75, mean=0.65, prob=0.5, e=0.8, local=0.35),
    }
    weights["matched"] = dict(weights["control"], mid=0.64, prob=0.38, local=0.22)
    out = []
    dense = []
    for k, scale in weights[mode].items():
        v = b[k]
        if m == "knn" and k not in ("w", "ch"):
            dense.append(normalize(v) * scale)
            continue
        if k not in ("w", "ch"):
            if m == "naive_bayes" and k not in ("dom", "prob", "cue", "par"):
                v = pair(v)
            v = normalize(sparse(v))
        out.append(v * scale)
    if m == "knn":
        return (cat(*out) if out else None, np.column_stack(dense))
    ans = cat(*out)
    if m == "naive_bayes":
        assert ans.data.min() >= 0
    return ans


def partition(tr, t, fold=None, f=None, va=None, aux=False):
    a, b, c = split(tr, t, fold, f, va)
    if not aux:
        c = []
    assert all(r["eligible"] for r in a + c)
    assert not {r["g"] for r in a + c} & {r["g"] for r in b}
    assert {r["g"] for r in c} <= {z["g"] for z in a}
    return a + c, b, np.r_[np.ones(len(a)), np.full(len(c), 0.12)]


def fit_model(b, m, c, rs, w):
    if m == "knn":
        return MixedKNN(design(b, m, c["mode"]), [r["sentiment"] for r in rs], c)
    return Predictor(m, c).fit(
        design(b, m, c["mode"]), np.array([r["sentiment"] for r in rs]), w
    )


class MixedKNN:
    """Exact cosine KNN on the concatenation, storing sparse and dense blocks separately."""

    def __init__(self, x, y, cfg):
        self.x = x
        self.labels, self.y = np.unique(y, return_inverse=True)
        self.cfg = cfg

    @staticmethod
    def norm(x):
        a, b = x
        n = (b * b).sum(1)
        if a is not None:
            n += np.asarray(a.multiply(a).sum(axis=1)).ravel()
        return np.sqrt(n.clip(1e-12))

    def neighbors(self, z):
        a, b = self.x
        u, v = z
        sim = v @ b.T
        if a is not None:
            sim += (u @ a.T).toarray()
        sim /= self.norm(z)[:, None] * self.norm(self.x)[None, :]
        assert np.isfinite(sim).all()
        ix = np.argsort(-sim, axis=1, kind="stable")[:, :63]
        return self.y[ix], np.maximum(1e-5, 1 - np.take_along_axis(sim, ix, 1))

    def vote(self, neighbors, c):
        k = c["param"]
        y, d = (v[:, :k] for v in neighbors)
        w = d ** (-c["distance"])
        counts = np.stack([(w * (y == i)).sum(1) for i in range(len(self.labels))], 1)
        return self.labels[
            (counts * np.bincount(self.y).astype(float) ** (-c["power"])).argmax(1)
        ]

    def predict(self, z):
        return self.vote(self.neighbors(z), self.cfg)
