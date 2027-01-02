"""Inference-only reconstruction of V6 text blocks. No corpus, labels or fitting."""

import hashlib
import os

import numpy as np

from ml.inference.v6_release_check import private_root
from ml.preprocessing.text import anonymize
from ml.training.v6affect_core import domain
from ml.training.v6affect_encode import HASHES, MODEL, pieces
from ml.training.v6post_segments import pieces as clauses
from ml.training.v6sem_core import TOPIC_PATTERNS, concept_counts, concepts, signals
from ml.training.v6sem_encode import D as SEM
from ml.training.v6sem_encode import digest
from ml.training.v6tri_core import cues
from ml.training.v6tri_robust import enrich
from ml.training.v6tri_windows import spans

PINS = {
    SEM
    / "encoder/model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    SEM
    / "encoder/tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    SEM
    / "anchors.npy": "5b7433719e98b2a3ea2b70f1af7bc8b06793508751d09f8dbe3f2419ce2c181f",
    **{MODEL / k: v for k, v in HASHES.items()},
}


def web_group(text):
    return "web-" + hashlib.sha256(text.encode()).hexdigest()


class Encoders:
    def __init__(self):
        root = private_root()
        for path, expected in PINS.items():
            if digest(root / path) != expected:
                raise ValueError(path)
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
        )
        import onnxruntime as ort
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(4)
        opts = dict(local_files_only=True, trust_remote_code=False)
        self.vtok = AutoTokenizer.from_pretrained(str(root / MODEL), **opts)
        self.vnet = (
            AutoModelForSequenceClassification.from_pretrained(
                str(root / MODEL), use_safetensors=True, **opts
            )
            .eval()
            .requires_grad_(False)
        )
        assert (
            self.vnet.config.id2label == {0: "NEG", 1: "POS", 2: "NEU"}
            and self.vtok.pad_token_id == 1
        )
        self.etok = Tokenizer.from_file(str(root / SEM / "encoder/tokenizer.json"))
        self.etok.no_padding()
        self.etok.no_truncation()
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 4
        opt.inter_op_num_threads = 1
        self.enet = ort.InferenceSession(
            str(root / SEM / "encoder/model.onnx"),
            opt,
            providers=["CPUExecutionProvider"],
        )
        self.anchors = np.load(root / SEM / "anchors.npy", allow_pickle=False).reshape(
            -1, 384
        )
        self.cache = {}

    def e5(self, texts, cache=False):
        # Only anonymized topic inputs, bounded in-memory vector cache by digest.
        keys = {web_group(s): s for s in texts}
        vec = {k: self.cache[k] for k in keys if cache and k in self.cache}
        missing = [k for k in keys if k not in vec]
        if missing:
            ids = [
                t.ids
                for t in self.etok.encode_batch(["query: " + keys[k] for k in missing])
            ]
            ids = [s if len(s) <= 256 else s[:255] + s[-1:] for s in ids]
            order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
            for j in range(0, len(order), 32):
                ix = order[j : j + 32]
                n = len(ids[ix[-1]])
                x = np.array([ids[i] + [1] * (n - len(ids[i])) for i in ix], np.int64)
                mask = (x != 1).astype(np.int64)
                inputs = dict(
                    input_ids=x, attention_mask=mask, token_type_ids=np.zeros_like(x)
                )
                y = self.enet.run(
                    None, {a.name: inputs[a.name] for a in self.enet.get_inputs()}
                )[0]
                avg = (y * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
                norm = (avg / np.linalg.norm(avg, axis=1, keepdims=True)).astype("f")
                for i, row in zip(ix, norm, strict=True):
                    vec[missing[i]] = row.copy()
        if cache:
            self.cache.update(vec)
            while len(self.cache) > 2048:
                self.cache.pop(next(iter(self.cache)))
        return np.stack([vec[web_group(t)] for t in texts])

    def viso(self, texts, window=False):
        keys = list(dict.fromkeys(texts))
        opts = (
            dict(truncation=True, max_length=128) if window else dict(truncation=False)
        )
        ids = self.vtok(keys, padding=False, verbose=False, **opts)["input_ids"]
        ids = [v if len(v) <= 256 else v[:255] + [2] for v in ids]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        torch = self.torch
        out = {}
        size = 48 if window else 24
        with torch.inference_mode():
            for j in range(0, len(order), size):
                ix = order[j : j + size]
                x = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(ids[i]) for i in ix],
                    batch_first=True,
                    padding_value=1,
                )
                mask = (x != 1).long()
                y = self.vnet(
                    input_ids=x, attention_mask=mask, output_hidden_states=True
                )
                blocks = [y.hidden_states[8][:, 0], y.logits]
                if not window:
                    last = y.hidden_states[-1]
                    blocks = [
                        last[:, 0],
                        (last * mask[:, :, None]).sum(1) / mask.sum(1)[:, None],
                    ] + blocks
                out.update(
                    zip(
                        [keys[i] for i in ix], torch.cat(blocks, 1).numpy(), strict=True
                    )
                )
        return out

    def rows(self, raw, parents=None, groups=None, topic_only=False):
        post = parents is None
        texts = [anonymize(t) for t in raw]
        ptexts = texts if post else [anonymize(t) if t else "" for t in parents]
        groups = groups if groups is not None else [web_group(p) for p in ptexts]
        assert len(texts) == len(ptexts) == len(groups) and texts
        extended = post and not topic_only
        seg = [clauses(t) if extended else [] for t in texts]
        keys = list(dict.fromkeys(texts + ptexts + sum(seg, [])))
        em = dict(zip(keys, self.e5(keys, cache=topic_only), strict=True))
        x = np.stack([em[t] for t in texts])
        dots = (x @ self.anchors.T).reshape(len(x), -1, 4).max(2)
        rel = dots - dots.mean(1, keepdims=True)
        scores = np.stack(
            [rel[:, :5].max(1), rel[:, 5:9].max(1), rel[:, 9:13].max(1)], 1
        )
        sem = np.hstack([rel, scores, scores - scores[:, [1, 2, 0]]]).astype("f")
        basic = [dict(text_basic=t) for t in texts]
        top = concept_counts(basic, "text_basic", TOPIC_PATTERNS) if post else None
        if not topic_only:
            cue = np.column_stack(
                [np.stack([signals(t) for t in texts]), concepts(basic).toarray()]
            ).astype("f")
            pts = [pieces(t) if post else [t] for t in texts]
            vi = self.viso(texts + ptexts + sum(pts, []))
            if post:
                units = [spans(t) for t in texts]
                win = self.viso(sum(units, []), True)
        rs = []
        for i, t in enumerate(texts):
            row = dict(
                text=t,
                e=x[i],
                par=em[ptexts[i]],
                sem=sem[i],
                g=groups[i],
                top=top[i] if post else None,
            )
            if not topic_only:
                l = np.stack([vi[s][-3:] for s in pts[i]])
                a = l[:, :2] - l[:, 2:]
                row.update(
                    cue=cue[i],
                    vi=vi[t][:-3],
                    logit=vi[t][-3:],
                    fixed=domain(t),
                    parts=np.r_[l[0], a.max(0), a.min(0), a.mean(0)],
                    parent_logits=vi[ptexts[i]][-3:],
                )
                if post:
                    row.update(
                        span=np.stack([win[s] for s in units[i]]),
                        scope=cues(t),
                        seg=np.stack([em[s] for s in seg[i]])
                        if seg[i]
                        else np.empty((0, 384), np.float32),
                    )
            rs.append(row)
        if extended:
            enrich(rs)
        return rs
