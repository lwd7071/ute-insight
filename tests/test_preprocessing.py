import unittest
import unicodedata
import numpy as np
from ml.preprocessing.text import basic, anonymize, normalize, load_dictionary, low_signal,features,independent_seed
from ml.preprocessing.data import ROOT,discover,make_groups,read_csv,raw_hashes
from ml.preprocessing.verify import ORIGINAL_HASHES,training_eligibility
from ml.preprocessing.feature_pipeline import fit_vectorizers,META

class TextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d=load_dictionary(ROOT/'configs/teencode.json')
    def clean(self,t):return normalize(t,self.d)[0]
    def test_basic_nfc(self):self.assertEqual(basic(unicodedata.normalize('NFD','  tiếng   Việt ')),'tiếng Việt')
    def test_whole_token(self):self.assertEqual(self.clean('MN ko biết token KNN 100k CS101 e=2.71'),'mọi người không biết token KNN 100k CS101 e=2.71')
    def test_context(self):
        self.assertEqual(self.clean('đk hp, đóng hp, có đc ko, thi ck'),'đăng ký học phần, đóng học phí, có được không, thi cuối kỳ')
        self.assertEqual(self.clean('hp kt ck e đc dc k mk b bn'),'hp kt ck e đc dc k mk b bn')
        self.assertEqual(self.clean('cho e hỏi, cho mk xin'),'cho em hỏi, cho mình xin')
    def test_emoji(self):
        self.assertEqual(self.clean('kooooo 😭!!!'),'không 😭!!!')
        f=features('kooooo 😭!!!',self.clean('kooooo 😭!!!'),['token:kooooo']);self.assertEqual(f['emoji_count'],1);self.assertEqual(f['exclamation_count'],3);self.assertEqual(f['elongated_word_count'],1)
    def test_anonymize(self):
        self.assertEqual(anonymize('0900000000 user@example.com https://example.com @someone [TAG] [IMAGE]'),'[PHONE] [EMAIL] [URL] [TAG] [TAG] [IMAGE]')
        self.assertEqual(self.clean('[PHONE] [TAG] [IMAGE] 40k'),'[PHONE] [TAG] [IMAGE] 40k')
    def test_off_and_idempotent(self):
        self.assertEqual(normalize('ib nhé',self.d,False)[0],'ib nhé');self.assertEqual(self.clean('ib nhé'),'nhắn tin nhé')
        for t in ['đki hp','ko dc ko','[TAG] cho e hỏi','mn ko biết','kooooo 😭!!!','một từ lạ']:
            self.assertEqual(self.clean(t),self.clean(self.clean(t)))
    def test_low_signal(self):
        for t in ['ké','chấm','ib','😭',':)))','huhu']:self.assertEqual(low_signal(t),'')
        self.assertEqual(low_signal('...'),'punctuation_only');self.assertEqual(low_signal('[TAG] [IMAGE]'),'marker_only');self.assertEqual(low_signal('up'),'bump_only')
    def test_train_filter_only(self):
        rs=[{'post_id':'P1','comment_id':'C1','split':s,'low_signal_reason':'punctuation_only'} for s in ['train','test']]; a,b=list(training_eligibility(rs,'comment'));self.assertEqual(a['eligible_ls02_sentiment'],0);self.assertEqual(b['eligible_ls02_sentiment'],1);self.assertEqual(a['eligible_ls02_spam'],1)
    def test_cv_seed_excludes_corpus_derived(self):
        seed=independent_seed(self.d);self.assertEqual(normalize('cho e hỏi, ko',seed)[0],'cho e hỏi, không');self.assertNotIn('mik',seed['safe_mappings']);self.assertTrue(all(r.get('origin')!='train_review' for r in seed['contextual_rules']))

class GroupTests(unittest.TestCase):
    def test_short_comment_does_not_join(self):
        data={'post':[{'post_id':'P1','text':'a short post'},{'post_id':'P2','text':'a different post'}],'comment':[{'comment_id':'C1','post_id':'P1','text':'ib'},{'comment_id':'C2','post_id':'P2','text':'ib'}]};self.assertEqual(discover(data),[])
    def test_duplicate_chain(self):
        post=[{'post_id':f'P{i}','text':'A long duplicated text phrase here'} for i in range(3)];data={'post':post,'comment':[]};c=discover(data);self.assertEqual(len(c),3);d={r['candidate_id']:{'decision':'accept','reason':'fixture confirmed substantive duplicate'} for r in c};g=make_groups(data,c,d);self.assertEqual(len(set(g.values())),1)
    def test_rejected_template_not_joined(self):
        data={'post':[{'post_id':'P1','text':'different A'},{'post_id':'P2','text':'different B'}],'comment':[{'comment_id':'C1','post_id':'P1','text':'[TAG] dạ em cảm ơn ạ'},{'comment_id':'C2','post_id':'P2','text':'[TAG] dạ em cảm ơn ạ'}]};c=discover(data);d={r['candidate_id']:{'decision':'reject','reason':'generic reply template'} for r in c};self.assertNotEqual(*make_groups(data,c,d).values())
    def test_raw_hash(self):self.assertEqual(raw_hashes(),ORIGINAL_HASHES)
    def test_holdout_fit_rejected(self):
        row={k:0 for k in META}|{'split':'test','text_basic':'test-only-sentinel','text_clean':'test-only-sentinel'}
        with self.assertRaises(AssertionError):fit_vectorizers([row],'basic')
    def test_holdout_word_not_in_vocabulary(self):
        row={k:0 for k in META}|{'split':'train','text_basic':'known training','text_clean':'known training'};v,_=fit_vectorizers([row],'basic');self.assertNotIn('holdoutsentinel',v['bow'].vocabulary_);self.assertEqual(v['bow'].transform(['holdoutsentinel']).nnz,0)

if __name__=='__main__':unittest.main()
