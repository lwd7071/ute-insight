"""B09 human-judged pooled retrieval evaluation, independent of classification Test."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from backend.app.corpus import Corpus
from backend.app.search import SearchService
from backend.app.schemas import SearchRequest
from ml.preprocessing.data import ROOT

OUT=ROOT/"reports/retrieval"
K=5
POOL_K=10
CANDIDATES={
    "post_only":{"mode":"post_only","post_weight":.5,"comment_weight":.5,"prefer_answers":False,"hide_spam":False},
    "combined_plain":{"mode":"post_and_comment","post_weight":.5,"comment_weight":.5,"prefer_answers":False,"hide_spam":False},
    **{f"combined_filtered_{int(w*100)}":{"mode":"post_and_comment","post_weight":w,"comment_weight":1-w,"prefer_answers":True,"hide_spam":True} for w in (.25,.5,.75)}
}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def read_queries(split):
    queries=json.loads((OUT/"queries.json").read_text(encoding="utf-8"))
    assert len({q["query_id"] for q in queries})==len(queries)
    assert len({q["intent_group"] for q in queries})==len(queries),"No intent duplicates across splits"
    return [q for q in queries if q["split"]==split]

def score_rank(ranked,grades,k=K):
    if len(ranked)!=len(set(ranked)) or any(pid not in grades for pid in ranked[:k]):
        raise ValueError("Missing or duplicate ranked thread judgments")
    gains=[grades[pid] for pid in ranked[:k]]
    dcg=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(gains))
    ideal=sorted(grades.values(),reverse=True)[:k]
    idcg=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(ideal))
    return {"precision_at_k":sum(g>=1 for g in gains)/k,
            "mrr_at_k":next((1/(i+1) for i,g in enumerate(gains) if g>=1),0),
            "ndcg_at_k":dcg/idcg if idcg else 0}

def pool(split):
    if split=="test": require_freeze()
    corpus=Corpus(ROOT); service=SearchService(corpus,ROOT)
    rows={}; ranking={}
    for q in read_queries(split):
        qid=q["query_id"]; ranking[qid]={}
        for name,config in CANDIDATES.items():
            service.ranking=service.ranking.model_copy(update={k:config[k] for k in ("post_weight","comment_weight")})
            req=SearchRequest(query=q["query"],mode=config["mode"],top_k=POOL_K,filters={
                "hide_spam":config["hide_spam"],"prefer_answers":config["prefer_answers"]})
            result=service.search(req)
            ranking[qid][name]=[h.post_id for h in result.results]
            for hit in result.results:
                hits=[("post",hit.post_id)]+[("comment",c.doc_id) for c in hit.matched_comments]
                for entity,eid in hits:
                    r=corpus.details[(entity,eid)]
                    key=(qid,entity,eid)
                    rows[key]={"query_id":qid,"query":q["query"],"entity":entity,"doc_id":eid,"post_id":r.post_id,
                               "safe_text":r.text_clean,"parent_text":corpus.posts[r.post_id].text_clean if entity=="comment" else "",
                               "relevance":"","reviewer":"","note":""}
    judgments=OUT/f"judgments_{split}.csv"
    if judgments.exists():
        raise ValueError("Judgment file exists; do not overwrite reviewer work.")
    with judgments.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(rows.values()))))
        writer.writeheader();writer.writerows(rows[key] for key in sorted(rows))
    save(OUT/f"pool_{split}.json",{"dataset_version":corpus.version,"split":split,"query_sha256":sha(OUT/"queries.json"),
        "ranking_config_sha256":sha(ROOT/"configs/search.yaml"),"candidate_config":CANDIDATES,"pool_k":POOL_K,
        "rankings":ranking,"documents":[{"query_id":k[0],"entity":k[1],"doc_id":k[2],"post_id":r["post_id"]} for k,r in sorted(rows.items())]})
    print(split,"queries",len(ranking),"pooled document judgments",len(rows),"pending reviewer labels")

def evaluate(split):
    if split=="test": require_freeze()
    path=OUT/f"pool_{split}.json"; pool_data=json.loads(path.read_text(encoding="utf-8"))
    if pool_data["query_sha256"]!=sha(OUT/"queries.json") or pool_data["ranking_config_sha256"]!=sha(ROOT/"configs/search.yaml") or pool_data["candidate_config"]!=CANDIDATES:
        raise ValueError("Queries/config changed after pooling")
    expected={(r["query_id"],r["entity"],r["doc_id"]):r["post_id"] for r in pool_data["documents"]}
    grades=defaultdict(dict);seen=set()
    with (OUT/f"judgments_{split}.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            key=(r["query_id"],r["entity"],r["doc_id"]); pid=r["post_id"]
            if key in seen or expected.get(key)!=pid or r["relevance"] not in {"0","1","2"} or not r["reviewer"].strip():
                raise ValueError("Each pooled document needs one verified reviewer/relevance 0/1/2")
            seen.add(key); g=int(r["relevance"]);grades[key[0]][pid]=max(g,grades[key[0]].get(pid,0))
    if seen!=set(expected):raise ValueError("Judgments incomplete")
    per_query={qid:{name:score_rank(ids,grades[qid]) for name,ids in ranks.items()} for qid,ranks in pool_data["rankings"].items()}
    means={name:{m:sum(q[name][m] for q in per_query.values())/len(per_query) for m in ("precision_at_k","mrr_at_k","ndcg_at_k")} for name in CANDIDATES}
    report={"split":split,"k":K,"dataset_version":pool_data["dataset_version"],"query_count":len(per_query),
            "judgments_sha256":sha(OUT/f"judgments_{split}.csv"),"pool_sha256":sha(path),"per_query":per_query,
            "means":means,"recall_at_k":None,"recall_reason":"Pooled judgments not exhaustive"}
    if split=="dev":
        candidates=[c for c in means if c.startswith("combined_filtered")]
        report["winner"]=min(candidates,key=lambda c:(-means[c]["ndcg_at_k"],-means[c]["mrr_at_k"],-means[c]["precision_at_k"],abs(CANDIDATES[c]["post_weight"]-.5),c))
        report["winner_config"]=CANDIDATES[report["winner"]]
    else:
        report["frozen_winner"]=require_freeze()["winner"]
    save(OUT/f"evaluation_{split}.json",report)
    print(split,report.get("winner",report.get("frozen_winner")),means)
    return report

def freeze():
    # Must have complete judged development pool; holdout not searched before this.
    if (OUT/"freeze_dev.json").exists():raise ValueError("Development ranking already frozen")
    r=evaluate("dev")
    save(OUT/"freeze_dev.json",{"winner":r["winner"],"winner_config":r["winner_config"],
         "query_sha256":sha(OUT/"queries.json"),"ranking_config_sha256":sha(ROOT/"configs/search.yaml"),
         "dev_evaluation_sha256":sha(OUT/"evaluation_dev.json")})
def require_freeze():
    p=OUT/"freeze_dev.json"
    if not p.exists():raise ValueError("Freeze judged development queries before holdout retrieval")
    f=json.loads(p.read_text(encoding="utf-8"))
    if f["query_sha256"]!=sha(OUT/"queries.json") or f["ranking_config_sha256"]!=sha(ROOT/"configs/search.yaml") or f["dev_evaluation_sha256"]!=sha(OUT/"evaluation_dev.json") or f["winner_config"]!=CANDIDATES[f["winner"]]:
        raise ValueError("Frozen development evidence changed")
    return f

def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["pool-dev","evaluate-dev","freeze-dev","pool-test","evaluate-test"])
    task=p.parse_args().command
    if task=="freeze-dev":freeze()
    else:
        action,split=task.split("-");(pool if action=="pool" else evaluate)(split)
if __name__=="__main__":main()
