"""Loopback-only demo adapter for trusted, private V6 artifacts. No training or Test access."""
from pathlib import Path
import hashlib, json, sys, time, os
from fastapi import FastAPI, HTTPException
import joblib
import uvicorn
ROOT=Path(os.environ["UTE_V6_SOURCE_ROOT"]).resolve()
sys.path.insert(0,str(ROOT))
from ml.inference.core import predict_rows, prepare_row
import numpy as np
from ml.training.config import registries
base='1a2a9b056bd74156b28c102bb922f09b'
tune='5bfaea469c9b4812b7bab6a311218824'
a=json.loads((ROOT/f'reports/models_a/raw_v6/{base}/experiment.json').read_text(encoding='utf-8'))
b=json.loads((ROOT/f'artifacts/raw_v6/{base}/cv_selection.json').read_text(encoding='utf-8'))
c=json.loads((ROOT/f'reports/models_a/raw_v6_post_sentiment/{tune}/experiment.json').read_text(encoding='utf-8'))
assert not a['test_opened'] and not a['test_scored'] and not c['test_opened'] and not c['test_scored']
tasks,models,_=registries()
runs={}
for key,val in a['results'].items():
    task,model=key.split('/')
    arm=b[key]['preferred_arm']
    row=val[arm]
    recipe=b[key]['winner']['recipe']
    cv=row['cv_macro_f1']
    if task=='post_sentiment':
        row=c['models'][model]['winner']
        recipe=row['recipe']
        cv=row['two_scheme_mean']
        source=tune
        train_count=1021
        synth=0
    else:
        source=base
        train_count=row['real_fit']+row['synthetic_fit']
        synth=row['synthetic_fit']
    path=ROOT/row['artifact']['path']
    assert path.resolve().is_relative_to(ROOT/'artifacts')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['artifact']['sha256']
    bundle=joblib.load(path)
    assert (bundle['model_id'],bundle['task_id'])==(model,task)
    perf={'run_id':source+'-'+model+'-'+task,'model_version':'private-v6-bc07ac9143f6'+('-tuned' if task=='post_sentiment' else ''),
          'feature_id':recipe['feature']['feature_id'],'context_required':bool(bundle['features'].context),
          **{k:row['validation'][k] for k in ('accuracy','macro_f1','weighted_f1','macro_precision','macro_recall')},
          'labels':row['validation']['labels'],'per_class':row['validation']['per_class'],'confusion_matrix':row['validation']['confusion_matrix'],
          'cv_macro_f1':cv,'evaluation_count':266 if task.startswith('post_') else 1205,
          'train_count':train_count,'synthetic_percent':None,
          'dataset_version':'v6-bc07ac9143f6','synthetic_fit':synth}
    runs[(model,task)]=(perf,bundle)
assert len(runs)==12
fallbacks={}
bc_run='v6bc-20270101-2218'
for owner in ('b','c'):
    report=json.loads((ROOT/f'reports/models_bc/raw_v6/{bc_run}/{owner}/experiment.json').read_text(encoding='utf-8'))
    assert report['version']=='v6-bc07ac9143f6' and not report['test_opened'] and not report['test_scored'] and len(report['results'])==12
    for key,arms in report['results'].items():
        task,model=key.split('/')
        assert models[model]['owner']==owner.upper()
        for arm,row in arms.items():
            artifact=row['artifact'];path=ROOT/artifact['path']
            assert path.resolve().is_relative_to(ROOT/'artifacts') and artifact['inference_replay_passed']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==artifact['sha256']
            bundle=joblib.load(path)
            assert (bundle['model_id'],bundle['task_id'])==(model,task)
            conf=row['selection'];metrics=row['validation']
            assert metrics['evaluation_count']==(266 if task.startswith('post_') else 1205)
            perf={'run_id':bc_run+'-'+model+'-'+task+'-'+arm,'model_version':'private-v6-bc07ac9143f6',
                'feature_id':conf['feature']['feature_id'],'context_required':bool(bundle['features'].context),
                **{k:metrics[k] for k in ('accuracy','macro_f1','weighted_f1','macro_precision','macro_recall')},
                'labels':metrics['labels'],'per_class':metrics['per_class'],'confusion_matrix':metrics['confusion_matrix'],
                'cv_macro_f1':conf['cv_macro_f1'],'evaluation_count':metrics['evaluation_count'],
                'train_count':row['real_fit']+row['synthetic_fit'],'synthetic_percent':round(conf['dose']*100),
                'dataset_version':'v6-bc07ac9143f6','synthetic_fit':row['synthetic_fit']}
            assert perf['context_required']==conf['feature']['context']
            (runs if arm=='primary' else fallbacks)[(model,task)]=(perf,bundle)
assert len(runs)==36
audit_path=ROOT/'data/raw/v6_label_audit_20270101/reviewed_v6/audit_report.json'
v5_report=json.loads((ROOT/'reports/models_a/raw_v5/be69d7d00a604229b0e507525578ee2e/experiment.json').read_text(encoding='utf-8'))
pins=v5_report['training_visible_artifact_sha256']
identity={'dataset_version':'v6-bc07ac9143f6','registry_profile':'v6_local',
          'release_sha256':hashlib.sha256(audit_path.read_bytes()).hexdigest(),
          'split_version':pins['manifest_train_validation.csv'],'cv_version':pins['cv_manifest.csv'],'test_locked':True}
app=FastAPI(title='Local V6 inference worker')
@app.get('/models')
def catalog():
    return {**identity,'items':[{'model_id':m,'task_id':t,'owner':models[m]['owner'],'status':'provisional','selected':perf,'fallback':fallbacks.get((m,t),(None,None))[0]} for (m,t),(perf,bundle) in runs.items()]}
@app.post('/predict')
def predict(body:dict):
    out={'predictions':[],'errors':[]}
    for t in body['task_ids']:
        for m in body['model_ids']:
            if (m,t) not in runs:continue
            perf,bundle=runs[m,t]
            primary=perf
            if perf['context_required'] and not (body.get('parent_text') or '').strip() and (m,t) in fallbacks:
                perf,bundle=fallbacks[m,t]
            p={'model_id':m,'task_id':t,'run_id':perf['run_id'],'model_version':perf['model_version'],
               'validation':perf,'score_type':bundle['score_type'],'selected_run_id':primary['run_id'],'selection_status':'provisional'}
            try:
                if tasks[t]['entity']!=body['entity_type']:raise ValueError('entity_task_mismatch')
                if perf['context_required'] and not (body.get('parent_text') or '').strip():raise ValueError('context_required')
                start=time.perf_counter()
                result=predict_rows(bundle,[body['text']],[body.get('parent_text')])[0]
                p.update(result,status='ok',latency_ms=(time.perf_counter()-start)*1000,context_used=perf['context_required'],
                         fallback_used=perf['run_id']!=primary['run_id'],explanation_status='not_available' if body.get('include_explanation') else None)
            except Exception as e:
                code=str(e) if str(e) in ('context_required','entity_task_mismatch') else 'inference_failed'
                p.update(status='unavailable' if code=='context_required' else 'error')
                out['errors'].append({'model_id':m,'task_id':t,'code':code,'message':'Local V6 model requires valid input and context.'})
            out['predictions'].append(p)
    return out
@app.post('/topic-affinity')
def topic(body:dict):
    perf,bundle=runs[body['model_id'],'post_topic']
    estimator=bundle['estimator']
    texts=[body['query'],*body.get('texts',[])]
    X=bundle['features'].transform([prepare_row(text,bundle) for text in texts])
    scores=np.asarray(estimator.predict_proba(X) if hasattr(estimator,'predict_proba') else estimator.decision_function(X),dtype=float)
    low=scores.min(axis=1,keepdims=True)
    span=scores.max(axis=1,keepdims=True)-low
    weights=np.divide(scores-low,span,out=np.full(scores.shape,.5),where=span>0)
    profiles=[dict(zip(map(str,estimator.classes_),map(float,row),strict=True)) for row in weights]
    return {'affinity':profiles[0],'profiles':profiles[1:],
            'model_version':perf['model_version'],'run_id':perf['run_id']}
if __name__=='__main__':
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get('UTE_V6_WORKER_PORT','8004')),log_level='info')
