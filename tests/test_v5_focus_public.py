import json
import unittest

import numpy as np

from ml.training.v5_focus_public import RECIPES, fit_candidate, learn_offsets


class PublicRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = json.loads(RECIPES.read_text(encoding="utf-8"))
        cls.dictionary = {"safe_mappings": {}, "contextual_rules": []}

    @staticmethod
    def rows(examples, groups):
        return [{"text_basic": text, "label": label, "split_group_id": str(g),
                 "post_text_basic": "xin hỏi ở đâu?", "is_synthetic": "0", "split": "train"}
                for g in range(groups) for label, text in examples.items()]

    def test_focus_predicts_from_text_and_keeps_fit_vocabulary(self):
        examples = {"negative": "không ổn", "neutral": "hỏi thời khóa biểu", "positive": "tuyệt vời"}
        rows = self.rows(examples, 4)
        task = {"target": "sentiment", "labels": list(examples)}
        profile = self.profiles["post_sentiment"]["naive_bayes"]
        model = fit_candidate(profile, "naive_bayes", task, rows, self.dictionary)
        held = ["từvựnghiếm", "không ổn"]
        self.assertNotIn("từvựnghiếm", model.features.blocks[0][0].vocabulary_)
        self.assertEqual(len(model.predict(held)), len(held))

    def test_role_knn_accepts_text_only_parent_context(self):
        examples = {"answer": "Bạn vào trang để xem", "follow_up_question": "Vậy bao giờ ạ?",
                    "other_opinion": "Mình nghĩ khá tiện", "thank_you": "Cảm ơn bạn"}
        rows = self.rows(examples, 5)
        task = {"target": "comment_role", "labels": list(examples)}
        model = fit_candidate(self.profiles["comment_role"]["knn"], "knn", task, rows, self.dictionary)
        prediction = model.predict(["Cảm ơn nhiều"], ["Cho bạn tài liệu"])
        self.assertEqual(len(prediction), 1)
        self.assertIn(prediction[0], examples)

    def test_role_calibration_only_accepts_real_train(self):
        examples = {"answer": "Bạn vào trang để xem", "follow_up_question": "Vậy bao giờ ạ?",
                    "other_opinion": "Mình nghĩ khá tiện", "thank_you": "Cảm ơn bạn"}
        rows = self.rows(examples, 9)
        task = {"target": "comment_role", "labels": list(examples)}
        profile = self.profiles["comment_role"]["naive_bayes"]
        offset, info = learn_offsets(profile, "naive_bayes", task, rows, self.dictionary)
        self.assertEqual(offset.shape, (len(examples),))
        self.assertTrue(np.isfinite(offset).all())
        self.assertEqual(info["inner_real_held"], len(rows))
        rows[0]["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "real Train"):
            learn_offsets(profile, "naive_bayes", task, rows, self.dictionary)
