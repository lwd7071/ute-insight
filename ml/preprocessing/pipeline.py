"""CLI for duplicate review, deterministic split, and dataset preprocessing."""
from __future__ import annotations
import argparse, hashlib, json, re
import yaml
from collections import Counter, defaultdict
from pathlib import Path
from .data import *
from .text import basic, anonymize, normalize, load_dictionary, low_signal, features, TOKEN

def cfg():return yaml.safe_load((ROOT/'configs'/'preprocessing.yaml').read_text(encoding='utf-8'))

def prepare():
    data=read_raw();report=audit(data);config=cfg()['duplicate_detection'];candidates=discover(data,config['near_duplicate_similarity'],config['min_comment_chars'],config['min_comment_tokens'],config['common_text_review_min_distinct_posts'])
    write_json(ROOT/'reports'/'data_audit.json',report)
    write_csv(ROOT/'reports'/'duplicate_candidates.csv',candidates)
    print('Audit:',{k:v['rows'] for k,v in report['entities'].items()},'candidates:',len(candidates))
    return data,candidates

def split():
    data=read_raw();report=audit(data);candidates=read_csv(ROOT/'reports'/'duplicate_candidates.csv');config=cfg();version=dataset_version()
    assert json.loads((ROOT/'reports'/'data_audit.json').read_text(encoding='utf-8'))['raw_sha256']==raw_hashes(),'Raw changed since audit'
    decisions={r['candidate_id']:r for r in read_csv(ROOT/'configs'/'duplicate_decisions.csv')}
    groups=make_groups(data,candidates,decisions);mapping,stats=split_groups(data,groups,config['seed'],tuple(config['split_ratios']))
    dc=config['duplicate_detection'];sizes=Counter(groups.values());large={g:n for g,n in sizes.items() if n>=dc['review_cluster_min_posts'] or n>=dc['review_cluster_fraction_of_posts']*len(groups)}
    if large:raise RuntimeError(f'Large reviewed group(s) require explicit review: {large}')
    manifest=[]
    for kind,rows in data.items():
        for r in rows:
            g=groups[r['post_id']];manifest.append({'entity_type':kind,'entity_id':entity_id(kind,r),'post_id':r['post_id'],'duplicate_group_id':g if sizes[g]>1 else '', 'split_group_id':g,'split':mapping[g],'dataset_version':version})
    bypost={r['post_id']:r['split'] for r in manifest if r['entity_type']=='post'}
    assert all(r['split']==bypost[r['post_id']] for r in manifest)
    assert all(bypost[r['post_a']]==bypost[r['post_b']] for r in candidates if decisions[r['candidate_id']]['decision']=='accept')
    write_csv(ROOT/'data'/'splits'/'split_manifest.csv',manifest)
    write_json(ROOT/'reports'/'split_report.json',stats|{'group_size_distribution':dict(Counter(sizes.values())),'largest_group':max(sizes.values()),'large_groups':large,'accepted_duplicate_edges':sum(d['decision']=='accept' for d in decisions.values()),'post_group_overlap':0,'accepted_edge_cross_split':0,'raw_sha256':raw_hashes()})
    write_csv(ROOT/'reports'/'duplicate_report.csv',[r|{'decision':decisions[r['candidate_id']]['decision'],'reason':decisions[r['candidate_id']]['reason']} for r in candidates])
    terms=Counter()
    trainids={(r['entity_type'],r['entity_id']) for r in manifest if r['split']=='train'}
    for kind,rows in data.items():
        for r in rows:
            if (kind,entity_id(kind,r)) in trainids:terms.update(w.casefold() for w in TOKEN.findall(anonymize(r['text'])))
    seed_terms='ko hok khum k0 k mn mng đc dc đk hp kt ck nch e hông ib rep gv sv ae pđt ctdt cđr ad acc cmt vs mik mk bn b tks thanks hk nt tl đky dk đki dki đg bth bt bthg lm j z v s đh'.split()
    write_csv(ROOT/'reports'/'train_teencode_candidates.csv',[{'token':x,'train_count':terms[x]} for x in seed_terms])
    print('Split:',stats)

def dataset_version():return 'csv-'+hashlib.sha256(json.dumps(raw_hashes(),sort_keys=True).encode()).hexdigest()[:12]

def process():
    before=raw_hashes();data=read_raw();audit(data);version=dataset_version();config=cfg()
    manifest=read_csv(ROOT/'data'/'splits'/'split_manifest.csv');key={(r['entity_type'],r['entity_id']):r for r in manifest}
    assert len(key)==sum(map(len,data.values()))
    dictpath=ROOT/config['text_preprocessing']['dictionary_path'];dictionary=load_dictionary(dictpath)
    report={'dataset_version':version,'raw_sha256':before,'dictionary_version':dictionary['dictionary_version'],'dictionary_sha256':digest(dictpath),'preprocess_config_sha256':digest(ROOT/'configs'/'preprocessing.yaml'),'entities':{},'train_only_dictionary_evidence': 'reports/train_teencode_candidates.csv','privacy_limitations':'Automated masking covers phone, email, URLs and explicit @ tags; names embedded in prose and other sensitive identifiers require human review before public release.'}
    for kind,rows in data.items():
        base_rows=[];processed=[];counts=Counter();rule_counts=Counter();split_counts=defaultdict(Counter)
        for r in rows:
            eid=entity_id(kind,r);m=key[(kind,eid)];assert m['post_id']==r['post_id'] and m['dataset_version']==version
            safe=anonymize(r['text']);clean,rules=normalize(r['text'],dictionary,config['text_preprocessing']['teencode_enabled']);assert clean==normalize(clean,dictionary,config['text_preprocessing']['teencode_enabled'])[0],f'Normalization not idempotent: {eid}'
            reason=low_signal(safe);f=features(r['text'],clean,rules)
            common={k:v for k,v in r.items() if k!='text'}|{k:m[k] for k in ('duplicate_group_id','split_group_id','split','dataset_version')}
            base_rows.append(common|{'text_display':safe,'text_basic':safe})
            processed.append(common|{'text_display':safe,'text_basic':safe,'text_clean':clean,'preprocess_version':'1.0.0','dictionary_version':dictionary['dictionary_version'],'is_low_signal':int(bool(reason)),'low_signal_reason':reason,'marker_only':int(reason=='marker_only'),'punctuation_only':int(reason=='punctuation_only'),'normalization_rule_ids':';'.join(rules)}|f)
            counts['rows']+=1;counts['normalized_rows']+=int(bool(rules));counts['low_signal_rows']+=int(bool(reason));counts['has_phone']+=f['has_phone'];counts['has_url']+=f['has_url'];counts['has_email']+=f['has_email'];split_counts[m['split']][reason or 'normal']+=1
            if m['split']=='train':rule_counts.update(rules)
        stem='posts' if kind=='post' else 'comments';write_csv(ROOT/'data'/'interim'/f'{stem}_cleaned.csv',base_rows);write_csv(ROOT/'data'/'processed'/f'{stem}_processed.csv',processed)
        report['entities'][kind]=dict(counts)|{'low_signal_by_split':{k:dict(v) for k,v in split_counts.items()},'train_rule_counts':dict(rule_counts)}
    assert raw_hashes()==before,'Raw changed!'
    write_json(ROOT/'reports'/'normalization_report.json',report)
    print('Processed:',report['entities'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['audit','split','process']);a=p.parse_args();{'audit':prepare,'split':split,'process':process}[a.phase]()
