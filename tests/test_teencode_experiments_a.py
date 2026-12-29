import copy
import re
import unittest
from types import SimpleNamespace
from ml.preprocessing.data import ROOT
from ml.preprocessing.text import load_dictionary, independent_seed, normalize
from ml.training.teencode_experiments_a import audit_seed_dictionary, audit_normalized_rows, group_metrics, transitions, choose


class TeencodeExperimentTests(unittest.TestCase):
    def setUp(self):
        self.full=load_dictionary(ROOT/"configs/teencode.json")
        self.seed=independent_seed(self.full)

    def test_seed_excludes_all_reviewed_rules(self):
        audit=audit_seed_dictionary(self.full,self.seed)
        self.assertEqual(audit["corpus_reviewed_rules_effective"],0)
        self.assertGreater(audit["corpus_safe_rules_removed"],0)
        self.assertGreater(audit["corpus_context_rules_removed"],0)
        self.assertNotIn("mik",self.seed["safe_mappings"])
        self.assertTrue(all(r.get("origin")!="train_review" for r in self.seed["contextual_rules"]))

    def test_contaminated_seed_detected(self):
        bad=copy.deepcopy(self.seed); bad["safe_mappings"]["mik"]=self.full["safe_mappings"]["mik"]
        with self.assertRaisesRegex(ValueError,"unexpected rules"): audit_seed_dictionary(self.full,bad)
        bad=copy.deepcopy(self.seed); bad["contextual_rules"].append(next(r for r in self.full["contextual_rules"] if r.get("origin")=="train_review"))
        with self.assertRaises(ValueError): audit_seed_dictionary(self.full,bad)

    def test_normalization_rebuilt_from_basic_and_full_clean_rejected(self):
        text="mik ko [PHONE] KNN 40k"; clean,rules=normalize(text,self.seed)
        full_clean,full_rules=normalize(text,self.full)
        self.assertNotEqual(clean,full_clean)
        self.assertIn("[PHONE] KNN 40k",clean)
        source={"text_basic":text,"sentiment":"neutral","text_clean":full_clean}
        dataset=SimpleNamespace(dictionary=self.full,rows={("post","P1"):source})
        task={"entity":"post","target":"sentiment"}
        row={"entity_id":"P1","text_basic":text,"text_clean":clean,"label":"neutral","teencode_match_count":len(rules),"negation_count":len(re.findall(r"\b(?:kh\u00f4ng|ch\u01b0a|ch\u1eb3ng|\u0111\u1eebng)\b",clean,re.I))}
        self.assertEqual(audit_normalized_rows(dataset,task,[row],self.seed,cv=True)["rows_verified"],1)
        with self.assertRaisesRegex(ValueError,"Normalization differs"):
            audit_normalized_rows(dataset,task,[{**row,"text_clean":full_clean,"teencode_match_count":len(full_rules)}],self.seed,cv=True)

    def test_subgroup_pair_and_error_transitions(self):
        rows=[{"entity_id":"1","teencode_match_count":1},{"entity_id":"2","teencode_match_count":0}]
        off=[{"entity_id":"1","true_label":"1","predicted_label":"0"},{"entity_id":"2","true_label":"0","predicted_label":"0"}]
        on=[{**off[0],"predicted_label":"1"},{**off[1],"predicted_label":"1"}]
        a=group_metrics(rows,off,["0","1"]); b=group_metrics(rows,on,["0","1"])
        self.assertEqual(a["rule_matched"]["count"],b["rule_matched"]["count"])
        self.assertEqual(transitions(rows,off,on)["corrected"],1); self.assertEqual(transitions(rows,off,on)["regressed"],1)
        with self.assertRaises(ValueError): transitions(rows,off,list(reversed(on)))

    def test_selection_cv_tie_defaults_off(self):
        a={"variant":"basic","cv_macro_f1_mean":.6,"cv_macro_f1_std":.1}
        b={**a,"variant":"teencode","validation":1}
        self.assertEqual(min((b,a),key=choose),a)
        self.assertEqual(min((a,{**b,"cv_macro_f1_mean":.7}),key=choose)["variant"],"teencode")


if __name__=="__main__":unittest.main()
