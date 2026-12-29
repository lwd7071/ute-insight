import copy
import unittest

from ml.training.config import registries
from ml.training.context_experiments_a import audit_partition, audit_pair, rank
from ml.training.data import LockedDataset


class ContextExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks, _, protocol = registries()
        cls.dataset = LockedDataset(dataset_version=protocol["dataset_version"])
        cls.task_id = "comment_role"
        cls.task = cls.tasks[cls.task_id]
        cls.basic = cls.dataset.partitions(cls.task_id, cls.task, fold=0)
        cls.context = cls.dataset.partitions(cls.task_id, cls.task, fold=0, context=True)

    def audit(self, partitions):
        return audit_partition(self.dataset, self.task_id, self.task, *partitions, fold=0, context=True)

    def test_context_parent_link_and_same_comment_rows(self):
        audit_pair(self.basic, self.context)
        result = self.audit(self.context)
        self.assertEqual(result["parent_text_rows_verified"], 2300)
        self.assertEqual(result["gold_post_label_fields"], 0)

    def test_reject_gold_post_label(self):
        fit, held, dictionary = copy.deepcopy(self.context)
        fit[0]["post_topic"] = "study"
        with self.assertRaisesRegex(ValueError, "Unexpected feature source"):
            self.audit((fit, held, dictionary))

    def test_reject_wrong_parent_text(self):
        fit, held, dictionary = copy.deepcopy(self.context)
        fit[0]["post_text_basic"] += "invalid"
        with self.assertRaisesRegex(ValueError, "Parent basic text mismatch"):
            self.audit((fit, held, dictionary))

    def test_reject_wrong_task_fold(self):
        fit, held, dictionary = copy.deepcopy(self.context)
        with self.assertRaises(ValueError):
            audit_partition(self.dataset, self.task_id, self.task, fit, held, dictionary, fold=1, context=True)

    def test_reject_changed_comment_fields(self):
        fit, held, dictionary = copy.deepcopy(self.context)
        fit[0]["text_basic"] += "invalid"
        with self.assertRaisesRegex(ValueError, "Context changes comment rows"):
            audit_pair(self.basic, (fit, held, dictionary))

    def test_tie_prefers_comment_only(self):
        off = {"context": False, "cv_macro_f1_mean": .5, "cv_macro_f1_std": .03}
        on = {**off, "context": True, "validation": 1}
        self.assertFalse(min((on, off), key=rank)["context"])
        self.assertTrue(min((off, {**on, "cv_macro_f1_mean": .6}), key=rank)["context"])


if __name__ == "__main__":
    unittest.main()
