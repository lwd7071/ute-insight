"""Read immutable CSVs, audit, candidate discovery, and group split."""
from __future__ import annotations
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
import csv, hashlib, json
import numpy as np
from .text import basic, anonymize, low_signal, TOKEN

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/'data'/'raw'
FILES={'post':RAW/'post - Sheet1.csv','comment':RAW/'comment - Sheet1.csv'}
LABELS={'post':{'topic':{'academic_affairs','study','buying_selling','daily_life','events','other'},'sentiment':{'positive','neutral','negative'},'is_spam':{'0','1'}},'comment':{'comment_role':{'answer','follow_up_question','other_opinion','thank_you'},'sentiment':{'positive','neutral','negative'},'is_spam':{'0','1'}}}
SCHEMAS={'post':['post_id','text','created_at','sentiment','is_spam','topic'],'comment':['comment_id','post_id','text','created_at','sentiment','is_spam','comment_role']}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def raw_hashes():return {p.name:digest(p) for p in FILES.values()}
def read_csv(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows,fields=None):
    rows=list(rows);path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or (list(rows[0]) if rows else [])
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def read_raw():return {k:read_csv(v) for k,v in FILES.items()}
def entity_id(kind,row):return row['post_id'] if kind=='post' else row['comment_id']
def audit(data):
    report={'raw_sha256':raw_hashes(),'entities':{}}
    for kind,rows in data.items():
        assert rows and list(rows[0])==SCHEMAS[kind],f'Unexpected {kind} schema'
        missing={k:sum(not (x.get(k) or '').strip() for x in rows) for k in SCHEMAS[kind]}
        dup_ids=sum(v-1 for v in Counter(entity_id(kind,r) for r in rows).values() if v>1)
        invalid_dates=0
        for r in rows:
            try:datetime.fromisoformat(r['created_at'])
            except ValueError:invalid_dates+=1
        invalid_labels={k:dict(Counter(r[k] for r in rows if r[k] not in classes)) for k,classes in LABELS[kind].items()}
        bytext=defaultdict(list)
        for r in rows:bytext[basic(r['text'])].append(r)
        duplicates=[v for v in bytext.values() if len(v)>1]
        lengths=np.array([len(basic(r['text'])) for r in rows])
        topics={k:dict(Counter(r[k] for r in rows)) for k in LABELS[kind]}
        report['entities'][kind]={'rows':len(rows),'missing':missing,'duplicate_ids':dup_ids,'invalid_dates':invalid_dates,'invalid_labels':invalid_labels,'labels':topics,'exact_duplicate_groups':len(duplicates),'exact_duplicate_extra_rows':sum(len(v)-1 for v in duplicates),'duplicate_groups_label_conflict':sum(any(len({r[k] for r in group})>1 for k in LABELS[kind]) for group in duplicates),'length_chars':{'min':int(lengths.min()),'median':float(np.median(lengths)),'p90':float(np.percentile(lengths,90)),'max':int(lengths.max())},'low_signal':dict(Counter(low_signal(anonymize(r['text'])) or 'normal' for r in rows))}
        if any(missing.values()) or dup_ids or invalid_dates or any(invalid_labels.values()):raise ValueError(f'{kind} audit failed: resolve schema issues before split')
    posts={r['post_id'] for r in data['post']};comments={r['post_id'] for r in data['comment']}
    report['orphan_comments']=sum(r['post_id'] not in posts for r in data['comment']);report['posts_without_comments']=len(posts-comments)
    if report['orphan_comments']:raise ValueError('Orphan comments')
    return report

def trigrams(text):return {text[i:i+3] for i in range(len(text)-2)}
def discover(data,threshold=.90,min_chars=20,min_tokens=5,common_min=5):
    """Exact and near candidates; only review decisions can union post groups."""
    candidates=[]
    for kind,rows in data.items():
        eligible=[];bytext=defaultdict(list)
        for r in rows:
            t=basic(r['text']); bytext[t].append(r)
            if kind=='comment' and (len(t)<min_chars or len(t.split())<min_tokens):continue
            if kind=='post' and len(t)<3:continue
            eligible.append((r,t,trigrams(t)))
        freq={t:len({r['post_id'] for r in group}) for t,group in bytext.items()}
        # Ordered by trigram count: pairs whose Jaccard could reach threshold only.
        eligible.sort(key=lambda x:len(x[2]))
        for i,(a,ta,sa) in enumerate(eligible):
            if not sa:continue
            for j in range(i+1,len(eligible)):
                b,tb,sb=eligible[j]
                if len(sa)<threshold*len(sb):break
                if a['post_id']==b['post_id']:continue
                if ta==tb:score=1.0;match='exact'
                else:
                    inter=len(sa&sb);score=inter/(len(sa)+len(sb)-inter) if inter else 0.0;match='near'
                    if score<threshold:continue
                ia,ib=entity_id(kind,a),entity_id(kind,b)
                if ia>ib:ia,ib=ib,ia;a1,b1=b,a
                else:a1,b1=a,b
                candidates.append({'candidate_id':f'{kind}:{ia}:{ib}','entity_type':kind,'entity_a':ia,'entity_b':ib,'post_a':a1['post_id'],'post_b':b1['post_id'],'match_type':match,'similarity':round(score,6),'common_template_flag':int(max(freq[ta],freq[tb])>=common_min),'short_post_flag':int(kind=='post' and (len(ta)<min_chars or len(tb)<min_chars or len(ta.split())<min_tokens or len(tb.split())<min_tokens))})
    return sorted(candidates,key=lambda r:r['candidate_id'])

def make_groups(data,candidates,decisions):
    ids=sorted(r['post_id'] for r in data['post']);parents={p:p for p in ids}
    def find(x):
        while parents[x]!=x:parents[x]=parents[parents[x]];x=parents[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parents[max(a,b)]=min(a,b)
    assert set(decisions)=={r['candidate_id'] for r in candidates},'Review every candidate before split'
    for r in candidates:
        d=decisions[r['candidate_id']];assert d['decision'] in {'accept','reject'} and d['reason'].strip()
        if d['decision']=='accept':union(r['post_a'],r['post_b'])
    groups={p:'G_'+find(p) for p in ids}
    return groups

def split_groups(data,groups,seed=42,ratios=(.70,.15,.15),trials=3500):
    """Seeded group assignment; minimize relative deviation for six label distributions."""
    groupids=sorted(set(groups.values())); ix={g:i for i,g in enumerate(groupids)}
    dimensions=[('post','__size__',''),('comment','__size__','')]+[(k,label,v) for k,fields in LABELS.items() for label,vs in fields.items() for v in sorted(vs)]
    dim={d:i for i,d in enumerate(dimensions)};matrix=np.zeros((len(groupids),len(dimensions)),dtype=np.int64)
    for kind,rows in data.items():
        for r in rows:
            i=ix[groups[r['post_id']]];matrix[i,dim[(kind,'__size__','')]]+=1
            for label in LABELS[kind]:matrix[i,dim[(kind,label,r[label])]]+=1
    totals=matrix.sum(axis=0);targets=np.array(ratios)[:,None]*totals
    # Penalize variance on relative-to-total scale and prioritize nonzero class support.
    scale=np.maximum(targets,1);rng=np.random.default_rng(seed);best=None;best_cost=float('inf')
    n=len(groupids); ntrain=round(n*ratios[0]);nval=round(n*ratios[1])
    for _ in range(trials):
        order=rng.permutation(n);parts=[order[:ntrain],order[ntrain:ntrain+nval],order[ntrain+nval:]]
        counts=np.stack([matrix[p].sum(axis=0) for p in parts]);cost=float(np.mean(((counts-targets)/scale)**2))
        cost+=50*float(np.sum(counts[:,2:]==0))
        # A rare positive class needs at least 4 in Train; no selection using model metrics.
        cost+=50*float(counts[0,dim[('post','sentiment','positive')]]<4)
        if cost<best_cost:best_cost=cost;best=(parts,counts)
    parts,counts=best
    if np.any(counts[:,2:]==0):raise RuntimeError('Cannot find split containing every label; review groups and protocol')
    names=['train','validation','test'];mapping={groupids[i]:names[k] for k,part in enumerate(parts) for i in part}
    detail={names[k]:{':'.join(d):int(counts[k,i]) for i,d in enumerate(dimensions)} for k in range(3)}
    return mapping,{'seed':seed,'trials':trials,'selection_cost':best_cost,'groups':len(groupids),'counts':detail,'target_ratios':list(ratios)}
