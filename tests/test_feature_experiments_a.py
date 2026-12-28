import unittest
import numpy as np
from ml.preprocessing.feature_pipeline import META
from ml.training.runner import prepare_partitions
from ml.training.feature_audit import FEATURE_ORDER, audit_feature_bundle
from ml.training.feature_experiments_a import rank


def row(i,split,text,label,length):
    return {**dict.fromkeys(META,0),"char_count":length,"word_count":2,"entity_id":str(i),"post_id":str(i),"split_group_id":str(i),"split":split,"text_basic":text,"text_clean":text,"label":label}


class FeatureExperimentTests(unittest.TestCase):
    def setUp(self):
        self.fit=[row(1,"train","alpha words","0",10),row(2,"train","beta other","1",20)]
        self.held=[row(3,"cv_validation","holdoutxyz novel","0",500),row(4,"cv_validation","beta words","1",12)]

    def prepare(self,feature):
        return prepare_partitions(self.fit,self.held,feature_id=feature,variant="basic",context=False)

    def test_all_feature_audits_and_dimension(self):
        dims={}
        for feature in FEATURE_ORDER:
            prepared=self.prepare(feature)
            audit=audit_feature_bundle(prepared,self.fit,self.held,feature_id=feature)
            self.assertEqual(audit["status"],"pass"); self.assertEqual(audit["heldout_fit_count"],0)
            dims[feature]=audit["feature_dimension"]
        self.assertEqual(dims["tfidf_hybrid"],dims["tfidf_word"]+dims["tfidf_char"])
        self.assertEqual(dims["tfidf_meta"],dims["tfidf_hybrid"]+len(META))

    def test_scaler_fit_train_only_and_no_clipping(self):
        p=self.prepare("tfidf_meta"); tr=p["transformer"]; i=META.index("char_count")
        self.assertEqual(tr.scaler.max_abs_[i],20)
        self.assertEqual(float(p["X_held"][0,p["X_held"].shape[1]-len(META)+i]),25)
        audit_feature_bundle(p,self.fit,self.held,feature_id="tfidf_meta")
        tr.scaler.max_abs_[i]=500
        with self.assertRaises(AssertionError): audit_feature_bundle(p,self.fit,self.held,feature_id="tfidf_meta")

    def test_contaminated_vocabulary_detected(self):
        p=self.prepare("tfidf_word"); p["transformer"].blocks[0][1].fit([r["text_basic"] for r in self.fit+self.held])
        with self.assertRaisesRegex(ValueError,"Vocabulary differs"): audit_feature_bundle(p,self.fit,self.held,feature_id="tfidf_word")

    def test_matrix_tampering_detected(self):
        p=self.prepare("bow"); p["X_train"]=p["X_train"]*2
        with self.assertRaises(AssertionError): audit_feature_bundle(p,self.fit,self.held,feature_id="bow")

    def test_ranking_cv_only(self):
        a={"feature_id":"tfidf_word","cv_macro_f1_mean":.6,"cv_macro_f1_std":.1}
        b={**a,"feature_id":"tfidf_char","cv_macro_f1_mean":.7,"validation":0}
        self.assertEqual(min((a,b),key=rank),b)
        self.assertEqual(min((a,{**a,"feature_id":"tfidf_char"}),key=rank),a)


if __name__=="__main__":unittest.main()
