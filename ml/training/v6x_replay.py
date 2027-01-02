"""Dependencies of the retained V6 classifiers and paired experiments."""

import json


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
