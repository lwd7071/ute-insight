"""Inference-only term lookup without a plaintext feature lexicon."""

from hashlib import sha256


class TermIndex:
    def __init__(self, vocabulary):
        self.columns = {sha256(t.encode()).digest(): i for t, i in vocabulary.items()}
        if len(self.columns) != len(vocabulary):
            raise ValueError("Non-unique feature mapping")

    def __len__(self):
        return len(self.columns)

    def __getitem__(self, term):
        return self.columns[sha256(term.encode()).digest()]
