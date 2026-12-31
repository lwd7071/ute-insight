"""B08 retrieval tests: synthetic relevance and fitted fixtures, no held-out labels."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest
import sklearn
from sklearn.naive_bayes import MultinomialNB
from fastapi.testclient import TestClient

from backend.app.corpus import Corpus
from backend.app.main import app, ROOT
from backend.app.schemas import PostListItem, SearchRequest
from backend.app.search import SearchService
from backend.app.search_labels import build_snapshot, load_snapshot, LabelsUnavailable
from ml.preprocessing.data import digest, write_json
from ml.preprocessing.text import load_dictionary
from ml.training.config import registries
from ml.inference.core import prepare_row, predict_rows
from ml.training.features import SparseFeatures
from ml.registry import ModelRegistry


def row(id, entity, pid, text, label, spam='0', sentiment='neutral', split='train'):
    return PostListItem(id=id, entity=entity, post_id=pid, split=split, text_basic=text, text_clean=text,
        topic=label if entity=='post' else None, comment_role=label if entity=='comment' else None,
        sentiment=sentiment, is_spam=spam)


@pytest.fixture
def synthetic():
    records = [row('p1','post','p1','academic schedule','study'),
               row('p2','post','p2','academic campus','study'),
               row('p3','post','p3','academic schedule','other',spam='1'),
               row('c1','comment','p1','academic schedule','answer'),
               row('c2','comment','p1','academic schedule','other_opinion'),
               row('c3','comment','p2','academic schedule','answer',spam='1'),
               row('c4','comment','p3','academic schedule','answer'),
               row('c5','comment','p2','campus maps','thank_you',split='validation')]
    return SimpleNamespace(version='csv-77e7dc2e929b',records=records,
                           posts={r.post_id:r for r in records if r.entity=='post'},search_timestamps={})


def search(service, **kwargs):
    return service.search(SearchRequest(query='academic schedule',**kwargs))


def test_rank_aggregation_filters_and_bounds(synthetic):
    service = SearchService(synthetic,ROOT)
    r = search(service)
    assert r.total == 2 and r.results[0].post_id == 'p1'
    first = r.results[0]
    assert first.relevance_score == pytest.approx(.5*first.post_cosine + .5*first.comment_score,abs=1e-6)
    assert first.matched_comment_count == first.comment_count == 2
    assert [c.doc_id for c in first.matched_comments] == ['c1','c2']
    assert not any(h.post_id == 'p3' or any(c.doc_id=='c3' for c in h.matched_comments) for h in r.results)
    assert r.label_policy == 'dataset_gold' and not r.label_runs
    assert r.ranking.selection_status == 'provisional_untuned'
    assert search(service,top_k=1,offset=1).results[0].post_id == r.results[1].post_id
    assert search(service,offset=20).results == []
    assert search(service,filters={'hide_spam':False}).total == 3
    assert search(service,filters={'topic':'events'}).total == 0
    assert search(service,filters={'sentiment':'positive'}).total == 0
    assert search(service,mode='comment_only').results[0].doc_type == 'comment'
    assert all(not h.matched_comments and h.comment_score==0 for h in search(service,mode='post_only').results)
    no_boost = search(service,filters={'prefer_answers':False})
    assert no_boost.results[0].matched_comments[0].relevance_score == no_boost.results[0].matched_comments[0].cosine_score
    assert service.search(SearchRequest(query='zzzxqzvjjqqq')).total == 0


@pytest.fixture
def registry_fixture(tmp_path, synthetic):
    shutil.copytree(ROOT/'configs',tmp_path/'configs')
    split = tmp_path/'data/splits/split_manifest.csv'; split.parent.mkdir(parents=True)
    split.write_text('synthetic fixture only\n'); cv=split.with_name('cv_manifest.csv');cv.write_text('synthetic CV fixture only\n')
    tasks, models, protocol = registries(tmp_path)
    dictionary = load_dictionary(tmp_path/'configs/teencode.json')
    provenance = {'dataset_version': protocol['dataset_version'], 'split_version':digest(split), 'cv_version':digest(cv),
        'dictionary_sha256':digest(tmp_path/'configs/teencode.json'), 'preprocessing_config_sha256':digest(tmp_path/'configs/preprocessing.yaml'),
        'preprocess_version':'1.0.0','dictionary_version':dictionary['dictionary_version'],
        'raw_sha256':{'fixture':'b'*64},'processed_sha256':{'fixture':'c'*64}}
    selected=[]
    for task,spec in tasks.items():
        labels=spec['labels']; mid='naive_bayes'; run=task+'-fixture'; context=task=='comment_role'
        feature=SparseFeatures('tfidf_word','basic',context)
        bundle={'model_id':mid,'task_id':task,'labels':labels,'score_type':models[mid]['score_type'],
                'dictionary':dictionary,'features':feature}
        rows=[{**prepare_row(f'synthetic feature {label} example {j}',bundle,
                 post_text='synthetic context' if context else None),'split':'train'} for label in labels for j in range(2)]
        feature.fit(rows); x=feature.transform(rows); bundle['estimator']=MultinomialNB().fit(x,[y for y in labels for _ in range(2)])
        folder=tmp_path/'artifacts/models'/mid/task/run; folder.mkdir(parents=True)
        artifact=folder/'pipeline.joblib'; joblib.dump(bundle,artifact)
        metrics={'validation':{'macro_f1':.5,'feature_dimension':x.shape[1]},'test':None,'cv':None}
        m={**provenance,'schema_version':1,'run_id':run,'model_id':mid,'task_id':task,'owner':models[mid]['owner'],
           'status':'completed','mode':'validation','model_version':'fixture','feature_id':'tfidf_word',
           'feature_version':digest(tmp_path/'configs/features.yaml'),'teencode_enabled':False,'context_required':context,
           'hyperparameters':{},'imbalance_policy':'none','labels':labels,'score_type':models[mid]['score_type'],
           'metrics':metrics,'artifact_path':'pipeline.joblib','artifact_sha256':digest(artifact),'environment':{'sklearn':sklearn.__version__}}
        write_json(folder/'metadata.json',m);write_json(folder/'metrics.json',metrics)
        selected.append({'model_id':mid,'task_id':task,'run_id':run,'artifact_sha256':m['artifact_sha256'],
                         'feature_id':'tfidf_word','variant':'basic','context':context,'params':{},'imbalance':'none',
                         'validation_macro_f1':.5,'fallback_validation_run_id':None,'test':None})
    write_json(tmp_path/'reports/models_fixture/provisional_config_fixture.json',{**provenance,
               'status':'provisional_pending_team_freeze','test_enabled':False,'configurations':selected})
    registry=ModelRegistry(tmp_path)
    assert all(registry.selected('naive_bayes',task) for task in tasks)
    return registry,tmp_path


def test_offline_prediction_snapshot_verified_and_not_gold(synthetic,registry_fixture):
    registry,root=registry_fixture
    before=SearchService(synthetic,root,registry)
    assert search(before,label_source='predicted').errors[0].code=='predicted_labels_unavailable'
    p=build_snapshot(synthetic,registry,root,'naive_bayes')
    labels,runs=load_snapshot(synthetic,registry,root,'naive_bayes')
    assert len(labels)==len(synthetic.records) and len(runs)==6
    # Independent parity: compare each stored label to its actual registered pipeline.
    for task,info in runs.items():
        entity=task.split('_')[0]; field={'post_topic':'topic','comment_role':'comment_role',
            'post_spam':'is_spam','comment_spam':'is_spam','post_sentiment':'sentiment','comment_sentiment':'sentiment'}[task]
        bundle=registry.load_pipeline(info['run_id'])
        rows=[r for r in synthetic.records if r.entity==entity]
        for r in rows:
            context=[synthetic.posts[r.post_id].text_basic] if bundle['features'].context else None
            assert getattr(labels[(entity,r.id)],field)==predict_rows(bundle,[r.text_basic],context)[0]['label']
    service=SearchService(synthetic,root,registry)
    pred=search(service,label_source='predicted',prediction_model_id='naive_bayes',filters={'hide_spam':False})
    assert pred.label_runs and pred.label_policy=='naive_bayes' and pred.results
    assert all(h.label_source=='predicted' and h.labels==labels[(h.doc_type,h.doc_id)] for h in pred.results)
    assert any(labels[(r.entity,r.id)]!=service.gold_labels[(r.entity,r.id)] for r in synthetic.records)
    # Stale or corrupt payload must never quietly fall back to gold.
    doc=json.loads(p.read_text()); doc['dataset_version']='stale';p.write_text(json.dumps(doc))
    stale=search(SearchService(synthetic,root,registry),label_source='predicted',prediction_model_id='naive_bayes')
    assert not stale.results and stale.errors[0].code=='predicted_labels_unavailable'
    p.write_text('[]');assert search(SearchService(synthetic,root,registry),label_source='predicted',prediction_model_id='naive_bayes').errors
    with pytest.raises(LabelsUnavailable): build_snapshot(synthetic,registry,root,'svm')
    default=build_snapshot(synthetic,registry,root)
    assert default.name=='labels_best_per_task_validation.json'
    assert search(SearchService(synthetic,root,registry),label_source='predicted',filters={'hide_spam':False}).label_policy=='best_per_task_validation'


def test_real_http_search_contract_and_privacy():
    with TestClient(app) as client:
        payload={'query':'đăng ký học phần','top_k':5}
        result=client.post('/api/v1/search',json=payload).json()
        assert result['dataset_version']=='csv-77e7dc2e929b'
        assert result['results'] and len({h['post_id'] for h in result['results']})==len(result['results'])
        assert all(0<=h['relevance_score']<=1 and h['label_source']=='gold' for h in result['results'])
        assert all(c['doc_id'] in {r.id for r in client.app.state.corpus.records if r.post_id==h['post_id'] and r.entity=='comment'}
                   for h in result['results'] for c in h['matched_comments'])
        assert client.post('/api/v1/search',json={**payload,'offset':-1}).status_code==422
        assert client.post('/api/v1/search',json={**payload,'prediction_model_id':'invalid'}).status_code==422
        hidden=client.post('/api/v1/search',json={**payload,'label_source':'predicted'}).json()
        if hidden['errors']:
            assert not hidden['results'] and hidden['errors'][0]['code']=='predicted_labels_unavailable'
        else:
            assert len(hidden['label_runs']) == 6
            assert all(r['label_source']=='predicted' for r in hidden['results'])
        assert all(r.split in ('train','validation') for r in client.app.state.corpus.records)
