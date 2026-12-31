import hashlib
import unittest

from ml.inference.core import prepare_row
from ml.preprocessing.public_v5_a import VERSION, public_text
from ml.preprocessing.text import independent_seed, load_dictionary, normalize
from ml.training.config import registries
from ml.training.v5_tree_forest import candidates, rank, stable_id, summarize_trials
from ml.registry.v5 import provenance
from ml.preprocessing.data import ROOT


class V5TreeForestTests(unittest.TestCase):
    def test_candidates_reproducible_and_valid(self):
        tasks, models, _ = registries()
        from ml.training.config import estimator_factory
        for model in ("decision_tree", "random_forest"):
            for task in tasks.values():
                a = candidates(model, task, 40, 42)
                self.assertEqual(a, candidates(model, task, 40, 42))
                self.assertEqual(len({stable_id(c) for c in a}), 40)
                self.assertEqual({c["variant"] for c in a}, {"basic", "teencode"})
                self.assertEqual({c["synthetic_percent"] for c in a}, {0,25,50,100})
                self.assertEqual(any(c["context"] for c in a), task["entity"] == "comment")
                for c in a:
                    estimator_factory(model, models)(c["params"], 42)

    def test_rank_uses_macro_f1_then_accuracy(self):
        a = {"cv_macro_f1": .7, "cv_accuracy": .8, "cv_std": .01, "candidate":{"synthetic_percent":0}, "candidate_id":"a"}
        b = {**a, "cv_macro_f1": .69, "cv_accuracy": .99, "candidate_id":"b"}
        self.assertLess(rank(a),rank(b))
        self.assertLess(rank({**a,"cv_accuracy":.81}),rank(a))
        c = {"feature":"tfidf_word","variant":"basic","context":False,"synthetic_percent":0,"params":{}}
        with self.assertRaisesRegex(ValueError,"Incomplete grouped CV"):
            summarize_trials([c],{})

    def test_public_inference_projection(self):
        from ml.training.features import SparseFeatures
        tr = SparseFeatures("tfidf_word","teencode",True)
        dictionary = independent_seed(load_dictionary(ROOT/"configs/teencode.json"))
        raw = "Bạn học tốt không? liên hệ example@example.com"
        post = "cho em hỏi đăng ký học phần"
        row = prepare_row(raw,{"features":tr,"dictionary":dictionary,"dataset_version":VERSION},post_text=post)
        self.assertEqual(row["text_basic"], public_text(raw)[0])
        self.assertEqual(row["text_clean"], normalize(public_text(raw)[0],dictionary)[0])
        self.assertEqual(row["post_text_basic"],public_text(post)[0])

    def test_v5_provenance_excludes_test_and_private_raw(self):
        p = provenance()
        self.assertEqual(p["dataset_version"],VERSION)
        self.assertEqual(set(p["raw_sha256"]),{"posts.csv","comments.csv"})
        self.assertFalse(any("test" in x for x in p["processed_sha256"]))

    def test_line_endings_allow_only_identical_report_data(self):
        from ml.registry.registry import report_digest_matches
        raw = b'{"value":1}\n'
        expected = hashlib.sha256(raw.replace(b'\n', b'\r\n')).hexdigest()
        self.assertTrue(report_digest_matches(raw,expected))
        self.assertFalse(report_digest_matches(b'{"value":2}\n',expected))
