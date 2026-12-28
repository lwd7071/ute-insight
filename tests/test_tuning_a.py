import unittest
import numpy as np
from scipy import sparse
from ml.preprocessing.feature_pipeline import META
from ml.models.naive_bayes import build_estimator as nb
from ml.models.knn import build_estimator as knn
from ml.training.imbalance import training_adjustment
from ml.training.runner import prepare_partitions, evaluate_prepared, run
from ml.training.tuning_a import audit_estimator, candidates, rank


def sample(i, split, label, text):
    return {**dict.fromkeys(META,0),"entity_id":str(i),"post_id":str(i),"split_group_id":str(i),"split":split,"label":label,"text_basic":text,"text_clean":text}


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.fit = [sample(i,"train","0","majority alpha") for i in range(6)] + [sample(6,"train","1","minority beta")]
        self.held = [sample(20,"cv_validation","0","alpha heldoutsentinel"),sample(21,"cv_validation","1","beta heldoutsentinel")]
        self.prepared = prepare_partitions(self.fit,self.held,feature_id="tfidf_word",variant="basic",context=False)
        self.task = {"labels":["0","1"]}

    def test_grid_budget_and_baseline_candidates(self):
        self.assertEqual(len(list(candidates("naive_bayes"))),16)
        self.assertEqual(len(list(candidates("knn"))),32)
        self.assertEqual(len({c['candidate_id'] for c in candidates('knn')}),32)

    def test_balanced_weights_train_only(self):
        X,y,kwargs,indices,details = training_adjustment(self.prepared["X_train"],self.prepared["y_train"],"balanced_sample_weight",42)
        self.assertTrue(sparse.issparse(X)); self.assertEqual(len(y),7)
        np.testing.assert_array_equal(indices,np.arange(7))
        np.testing.assert_allclose(kwargs["sample_weight"], [7/12]*6+[7/2])
        self.assertAlmostEqual(details['effective_class_weight_sums']['0'],3.5)
        self.assertAlmostEqual(details['effective_class_weight_sums']['1'],3.5)

    def test_oversample_cap_and_reproducibility(self):
        a=training_adjustment(self.prepared['X_train'],self.prepared['y_train'],'capped_random_oversample',42)
        b=training_adjustment(self.prepared['X_train'],self.prepared['y_train'],'capped_random_oversample',42)
        self.assertEqual(a[4]['effective_class_counts'],{'0':6,'1':3})
        np.testing.assert_array_equal(a[3],b[3]); self.assertTrue(np.all(a[3]<7)); self.assertTrue(sparse.issparse(a[0]))
        self.assertNotIn('heldoutsentinel',self.prepared['transformer'].blocks[0][1].vocabulary_)

    def test_weighted_model_state_and_heldout_unchanged(self):
        for model_id,factory,policy,params in [('naive_bayes',nb,'balanced_sample_weight',{}),('knn',knn,'capped_random_oversample',{'n_neighbors':3})]:
            _,model,m,pred=evaluate_prepared(factory,params,42,self.task,self.prepared,score_type='probability_uncalibrated',imbalance=policy)
            self.assertTrue(audit_estimator(model_id,model,self.prepared,policy,42,m['imbalance_adjustment']))
            self.assertEqual([r['entity_id'] for r in pred],['20','21'])
            self.assertEqual(m['evaluation_count'],2); self.assertEqual(m['train_count'],7)

    def test_invalid_model_policy_rejected(self):
        with self.assertRaisesRegex(ValueError,'unsupported'):
            run('knn','post_spam',imbalance='balanced_sample_weight')

    def test_selection_rule(self):
        a={'cv_macro_f1_mean':.6,'cv_macro_f1_std':.1,'imbalance':'none','candidate_id':'a'}
        b={**a,'cv_macro_f1_mean':.7,'imbalance':'balanced_sample_weight','candidate_id':'b'}
        self.assertEqual(min([a,b],key=rank),b)
        self.assertEqual(min([a,{**a,'imbalance':'balanced_sample_weight','candidate_id':'b'}],key=rank),a)


if __name__=='__main__': unittest.main()
