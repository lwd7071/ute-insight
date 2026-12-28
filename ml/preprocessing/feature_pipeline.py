"""Fit sparse features on the locked TRAIN split only; transform held-out data."""
from pathlib import Path
import re
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
import joblib
import sklearn
from .data import ROOT,read_csv,write_csv,write_json,digest
from .text import load_dictionary,independent_seed,normalize

META=['char_count','word_count','question_count','exclamation_count','emoji_count','has_price','has_phone','phone_count','has_url','url_count','has_email','tag_count','has_image','uppercase_ratio','elongated_word_count','teencode_match_count','negation_count','has_contact_term']
WORD_PATTERN=r'\[(?:tag|image|phone|email|url|user)\]|[^\W_]+|[!?]+|[\U0001F000-\U0001FAFF\u2600-\u27BF]'

def vectorizers():
    return {'bow':CountVectorizer(token_pattern=WORD_PATTERN,ngram_range=(1,1),max_features=15000),
            'tfidf_word':TfidfVectorizer(token_pattern=WORD_PATTERN,ngram_range=(1,2),max_features=20000,sublinear_tf=True),
            'tfidf_char':TfidfVectorizer(analyzer='char',ngram_range=(2,5),max_features=30000,sublinear_tf=True)}

def metadata(rows,variant):
    result=np.array([[float(r[k]) for k in META] for r in rows],dtype=np.float64)
    if variant=='basic':
        result[:,META.index('teencode_match_count')]=0
        result[:,META.index('negation_count')]=[len(re.findall(r'\b(?:không|chưa|chẳng|đừng)\b',r['text_basic'],re.I)) for r in rows]
    assert np.isfinite(result).all() and (result>=0).all()
    return sparse.csr_matrix(result)

def fit_vectorizers(train_rows,variant):
    assert train_rows and all(r['split']=='train' for r in train_rows),'Feature fit can only receive Train rows'
    field='text_basic' if variant=='basic' else 'text_clean'; models=vectorizers()
    for v in models.values():v.fit([r[field] for r in train_rows])
    scaler=MaxAbsScaler().fit(metadata(train_rows,variant));return models,scaler

def cv_fold_rows(entity,task_id,fold):
    """Return fold-local inputs with fixed pre-corpus seed rules; never use global clean text."""
    assert entity in {'post','comment'} and fold in {0,1,2}
    stem='posts' if entity=='post' else 'comments';idfield='post_id' if entity=='post' else 'comment_id'
    rows=[r for r in read_csv(ROOT/'data'/'processed'/f'{stem}_processed.csv') if r['split']=='train']
    cv={r['entity_id']:int(r['cv_validation_fold']) for r in read_csv(ROOT/'data/splits/cv_manifest.csv') if r['task_id']==task_id and r['entity_type']==entity}
    assert set(cv)=={r[idfield] for r in rows},'Invalid task ID or incomplete CV manifest'
    dictionary=independent_seed(load_dictionary(ROOT/'configs/teencode.json'));fit=[];held=[]
    for r in rows:
        clean,rules=normalize(r['text_basic'],dictionary);r={**r,'text_clean':clean,'dictionary_version':dictionary['dictionary_version'],'teencode_match_count':len(rules),'negation_count':len(re.findall(r'\b(?:không|chưa|chẳng|đừng)\b',clean,re.I))}
        if cv[r[idfield]]==fold:r['split']='cv_validation';held.append(r)
        else:fit.append(r)
    assert not ({r['split_group_id'] for r in fit}&{r['split_group_id'] for r in held})
    return fit,held

def join_comment_context(comments,posts):
    """Join post text only, not post label columns; require consistent grouping."""
    index={r['post_id']:r for r in posts}
    result=[]
    for c in comments:
        p=index[c['post_id']];assert c['split_group_id']==p['split_group_id'];assert c['split']==p['split']
        result.append({**c,'post_text_basic':p['text_basic'],'post_text_clean':p['text_clean']})
    return result

def build():
    out=ROOT/'artifacts'/'features';out.mkdir(parents=True,exist_ok=True);summary=[]
    for entity,stem,idfield in [('post','posts','post_id'),('comment','comments','comment_id')]:
        rows=read_csv(ROOT/'data'/'processed'/f'{stem}_processed.csv'); parts={k:[r for r in rows if r['split']==k] for k in ('train','validation','test')}
        for variant in ('basic','teencode'):
            field='text_basic' if variant=='basic' else 'text_clean'; d=out/entity/variant;d.mkdir(parents=True,exist_ok=True)
            models,scaler=fit_vectorizers(parts['train'],variant)
            bundle=d/'vectorizers.joblib';joblib.dump({'vectorizers':models,'meta_scaler':scaler,'meta_columns':META,'text_field':field,'fit_split':'train','variant':variant,'dataset_version':rows[0]['dataset_version'],'dictionary_version':rows[0]['dictionary_version'],'cv_warning':'Refit every learned transform in each fold; for corpus-derived teencode use fold-local dictionary or independent fixed seed.'},bundle,compress=3)
            sizes={}
            for split,rs in parts.items():
                matrices={k:v.transform([r[field] for r in rs]).tocsr() for k,v in models.items()}
                matrices['tfidf_hybrid']=sparse.hstack((matrices['tfidf_word'],matrices['tfidf_char']),format='csr');matrices['tfidf_meta']=sparse.hstack((matrices['tfidf_hybrid'],scaler.transform(metadata(rs,variant))),format='csr')
                for k,m in matrices.items():
                    assert m.shape[0]==len(rs) and (m.data>=0).all() and np.isfinite(m.data).all();sparse.save_npz(d/f'{split}_{k}.npz',m,compressed=True)
                sizes[split]={k:list(m.shape) for k,m in matrices.items()}
                write_csv(d/f'{split}_rows.csv',[{'row_index':i,'entity_id':r[idfield],'post_id':r['post_id'],'split_group_id':r['split_group_id'],'split':split} for i,r in enumerate(rs)])
            summary.append({'entity':entity,'variant':variant,'fit_split':'train','fit_count':len(parts['train']),'train_ids_checksum':__import__('hashlib').sha256('\n'.join(r[idfield] for r in parts['train']).encode()).hexdigest(),'bundle':str(bundle.relative_to(ROOT)),'bundle_sha256':digest(bundle),'shapes':sizes})
    write_json(ROOT/'reports'/'feature_report.json',{'sklearn_version':sklearn.__version__,'meta_columns':META,'runs':summary,'fitted_only_on':'train','validation_test_transform_only':True,'context_features':'Context will be joined by post_id and fitted inside supervised experiment; no label columns in matrix.'})
    print('Feature bundles:',len(summary),'sparse matrices:',len(summary)*3*5)

if __name__=='__main__':build()
