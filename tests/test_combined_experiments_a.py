import unittest

from ml.training.combined_experiments_a import rank_final


class CombinedExperimentTests(unittest.TestCase):
    def test_validation_primary_and_no_test_metric(self):
        a = {"validation": {"metrics": {"macro_f1": .6}}, "cv_macro_f1_mean": .4, "cv_macro_f1_std": .1, "context": False, "variant": "basic"}
        b = {**a, "validation": {"metrics": {"macro_f1": .5}}, "cv_macro_f1_mean": .9, "test": {"macro_f1": 1}}
        self.assertIs(min((b, a), key=rank_final), a)

    def test_tie_prefers_simpler_configuration(self):
        a = {"validation": {"metrics": {"macro_f1": .6}}, "cv_macro_f1_mean": .5, "cv_macro_f1_std": .1, "context": False, "variant": "basic"}
        b = {**a, "context": True, "variant": "teencode"}
        self.assertIs(min((b, a), key=rank_final), a)
