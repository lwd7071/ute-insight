"""Verify split integrity, holdout isolation, CV feasibility and provenance."""
from __future__ import annotations
import json, re, hashlib
from collections import defaultdict,Counter
import numpy as np
import joblib
from scipy.sparse import load_npz
from sklearn.model_selection import StratifiedGroupKFold
from .data import ROOT,read_csv,write_csv,write_json,read_raw,raw_hashes,LABELS,discover,entity_id,digest
from .text import PHONE,EMAIL,URL,anonymize,normalize,load_dictionary
from .feature_pipeline import META,metadata

ORIGINAL_HASHES={'post - Sheet1.csv':'9c17696f67bc3e6a67d09852148078e88f7e932bd0f0bc81ce1afe61fe4e896a','comment - Sheet1.csv':'f6fbbc6f733bd552fd331578a3c0ceb919a2870c2465ae5a71cd6f2c8ba56861'}

def training_eligibility(rows,entity):
    """Default LS01 all valid. LS02 is only an alternative TRAIN subset for sentiment/role."""
    for r in rows:
        reason=r['low_signal_reason'];is_train=r['split']=='train';exclude=is_train and reason in {'punctuation_only','bump_only'}
        yield {'entity_type':entity,'entity_id':r['comment_id'] if entity=='comment' else r['post_id'],'split':r['split'],'low_signal_reason':reason,'eligible_ls01':1,'eligible_ls02_sentiment':int(not exclude),'eligible_ls02_topic_or_role':int(not exclude),'eligible_ls02_spam':1}

def build_cv(rows,kind):
    train=[r for r in rows if r['split']=='train'];ids=[r['comment_id'] if kind=='comment' else r['post_id'] for r in train];groups=np.array([r['split_group_id'] for r in train]);out=[];summary={}
    for task,classes in LABELS[kind].items():
        y=np.array([r[task] for r in train]);selected=None
        for seed in range(42,542):
            cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed)
            folds=list(cv.split(np.zeros(len(y)),y,groups));
            if all(set(y[a])==set(classes) and set(y[b])==set(classes) and not(set(groups[a])&set(groups[b])) for a,b in folds):selected=(seed,folds);break
        if not selected:raise RuntimeError(f'No valid 3-fold split for {kind}:{task}')
        seed,folds=selected;summary[task]={'seed':seed,'n_splits':3,'class_support':[]}
        for i,(a,b) in enumerate(folds):
            summary[task]['class_support'].append({'fold':i,'train':dict(Counter(y[a].tolist())),'validation':dict(Counter(y[b].tolist())),'group_overlap':0})
            task_id='comment_role' if task=='comment_role' else f'{kind}_'+('spam' if task=='is_spam' else task)
            for j in b:out.append({'entity_type':kind,'task_id':task_id,'entity_id':ids[j],'split_group_id':groups[j],'cv_validation_fold':i})
    return out,summary

def verify():
    assert raw_hashes()==ORIGINAL_HASHES,'Raw SHA-256 mismatch'
    raw=read_raw();manifest=read_csv(ROOT/'data/splits/split_manifest.csv');post={r['post_id']:r for r in manifest if r['entity_type']=='post'}
    groups=defaultdict(set)
    for r in manifest:groups[r['split_group_id']].add(r['split']);assert r['split']==post[r['post_id']]['split'];assert r['split_group_id']==post[r['post_id']]['split_group_id']
    assert all(len(s)==1 for s in groups.values());assert len(manifest)==4187
    candid=discover(raw);dec={r['candidate_id']:r for r in read_csv(ROOT/'reports/duplicate_report.csv')};assert set(dec)=={r['candidate_id'] for r in candid}
    accepted=[r for r in dec.values() if r['decision']=='accept'];assert all(post[r['post_a']]['split']==post[r['post_b']]['split'] for r in accepted)
    report={'raw_unchanged':True,'raw_sha256':raw_hashes(),'post_group_overlap':0,'split_group_overlap':0,'accepted_duplicate_edge_cross_split':0,'accepted_duplicate_edges':len(accepted),'rejected_duplicate_links':len(dec)-len(accepted),'all_rows_retained':True,'all_classes_present_in_all_splits':True,'normalized_long_text_cross_split_exceptions':[],'cv':{},'privacy_scan':{},'low_signal_ablation':{},'notes':['Shared generic short responses are expected and not a thread leak.','Masked identifiers can collapse different originals into identical generic marker strings.','Label proportions were used only for deterministic group stratification; no model metrics were used.','All processed CSVs include Test for archival/evaluation; fit uses Train only. Test performance has not been evaluated.']}
    existing={(r['entity_type'],r['entity_id']):r for r in manifest};cvrows=[];elig=[];dictionary=load_dictionary(ROOT/'configs/teencode.json')
    exception_reason={'[TAG] dạ em cảm ơn ạ':'generic gratitude formula, independently occurring in multiple threads','[PHONE] nhắn tin mình ạ':'masking collapses distinct contact information into a generic contact template','[TAG] [URL] [TAG] [TAG] [IMAGE]':'marker-only structure after masking; no substantive text'}
    for kind,stem in [('post','posts'),('comment','comments')]:
        rows=read_csv(ROOT/'data/processed'/f'{stem}_processed.csv');assert len(rows)==len(raw[kind]);assert {entity_id(kind,r) for r in rows}=={entity_id(kind,r) for r in raw[kind]}
        bytext=defaultdict(list);raw_idx={entity_id(kind,r):r for r in raw[kind]}
        for r in rows:
            key=(kind,entity_id(kind,r));assert r['split']==existing[key]['split'];source=raw_idx[key[1]]
            assert all(r[k]==source[k] for k in LABELS[kind]);assert all(float(r[k])>=0 for k in META)
            assert r['text_display']==anonymize(source['text']);assert r['text_clean']==normalize(source['text'],dictionary)[0]
            if len(r['text_clean'])>=20 and len(r['text_clean'].split())>=5:bytext[r['text_clean']].append(r)
        for s in ('train','validation','test'):
            for task,classes in LABELS[kind].items():assert {r[task] for r in rows if r['split']==s}==set(classes)
        for t,rs in bytext.items():
            if len({r['split'] for r in rs})>1:
                assert t in exception_reason,'Unexpected normalized cross-split exact long text'
                report['normalized_long_text_cross_split_exceptions'].append({'entity_type':kind,'entity_ids':[entity_id(kind,r) for r in rs],'splits':sorted({r['split'] for r in rs}),'reason':exception_reason[t]})
        scan={name:sum(bool(regex.search(r['text_display']) or regex.search(r['text_clean'])) for r in rows) for name,regex in [('phone_pattern',PHONE),('email_pattern',EMAIL),('url_pattern',URL),('long_digit_sequence',re.compile(r'(?<!\d)\d{9,}(?!\d)'))]};assert not any(scan.values());report['privacy_scan'][kind]=scan
        rr,ss=build_cv(rows,kind);cvrows.extend(rr);report['cv'][kind]=ss
        e=list(training_eligibility(rows,kind));assert all(r['eligible_ls02_sentiment']==1 and r['eligible_ls02_topic_or_role']==1 and r['eligible_ls02_spam']==1 for r in e if r['split']!='train');elig.extend(e);report['low_signal_ablation'][kind]={'all_valid_baseline':len(e),'ls02_train_excluded_sentiment_or_role':sum(not r['eligible_ls02_sentiment'] for r in e),'heldout_excluded':0,'spam_excluded':0}
    write_csv(ROOT/'data/splits/cv_manifest.csv',cvrows);write_csv(ROOT/'data/splits/train_eligibility.csv',elig)
    feature_report=json.loads((ROOT/'reports/feature_report.json').read_text(encoding='utf-8'));assert feature_report['fitted_only_on']=='train' and feature_report['validation_test_transform_only']
    for run in feature_report['runs']:
        assert run['fit_split']=='train';kind=run['entity'];ids=[r['entity_id'] for r in manifest if r['entity_type']==kind and r['split']=='train'];assert run['fit_count']==len(ids);assert run['train_ids_checksum']==hashlib.sha256('\n'.join(ids).encode()).hexdigest();assert digest(ROOT/run['bundle'])==run['bundle_sha256']
        bundle=joblib.load(ROOT/run['bundle']);field=bundle['text_field'];stem='posts' if kind=='post' else 'comments';idfield='post_id' if kind=='post' else 'comment_id';rs=read_csv(ROOT/'data/processed'/f'{stem}_processed.csv');train=[r for r in rs if r['split']=='train'];directory=(ROOT/run['bundle']).parent
        # Verify vocabulary and IDF against actual train docs, not only report metadata.
        for name,v in bundle['vectorizers'].items():
            seen=set();analyze=v.build_analyzer()
            for r in train:seen.update(analyze(r[field]))
            assert set(v.vocabulary_)<=seen,'Vocabulary contains holdout-only features'
            if hasattr(v,'idf_'):
                x=v.transform([r[field] for r in train]);df=np.asarray(x.getnnz(axis=0));expected=np.log((1+len(train))/(1+df))+1
                assert np.allclose(v.idf_,expected),'IDF disagrees with Train document frequencies'
        assert np.allclose(bundle['meta_scaler'].max_abs_,metadata(train,run['variant']).max(axis=0).toarray().ravel())
        for sp in ('train','validation','test'):
            row_manifest=read_csv(directory/f'{sp}_rows.csv');expected_ids=[r[idfield] for r in rs if r['split']==sp];assert [r['entity_id'] for r in row_manifest]==expected_ids
            for name,shape in run['shapes'][sp].items():
                x=load_npz(directory/f'{sp}_{name}.npz');assert list(x.shape)==shape and x.shape[0]==len(expected_ids) and (x.data>=0).all() and np.isfinite(x.data).all()
    report['feature_fit_verified']='Train ID checksums, fit counts, bundle hashes, vocabulary membership, IDF against Train document frequencies, metadata scaler max_abs and 60 sparse matrix shapes/order verified. Validation/Test transform-only.'
    write_json(ROOT/'reports/leakage_report.json',report)
    print('Leakage verification: PASS. Raw unchanged, 0 group overlaps, 0 accepted edge crossings, 6 task CV manifests,',len(report['normalized_long_text_cross_split_exceptions']),'documented benign normalized duplicates.')

if __name__=='__main__':verify()
