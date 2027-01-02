"""Read only archived Train and Validation partitions."""

import json
from pathlib import Path

from ml.preprocessing.data import digest as digest
from ml.preprocessing.data import read_csv

D = Path("artifacts/v6sem")
P = Path("reports/models_a/v6sem")
BASE = Path("artifacts/raw_v6/1a2a9b056bd74156b28c102bb922f09b")


def rows(part, kind):
    if (
        not __debug__
        or part not in ("train", "validation")
        or kind not in ("post", "comment")
    ):
        raise ValueError("Unauthorized split or runtime")
    path = BASE / part / (kind + "s.csv")
    expected = json.loads(Path("artifacts/v6x/control/inputs.json").read_text())[
        "hashes"
    ][path.as_posix().replace("/", chr(92))]
    assert digest(path) == expected
    r = read_csv(path)
    assert all(x["is_synthetic"] == "0" and x["split"] == part for x in r)
    return r
