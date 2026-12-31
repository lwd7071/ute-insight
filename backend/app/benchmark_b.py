"""B12 real localhost HTTP benchmark; no training or classification Test."""
import json
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
import sklearn
from ml.preprocessing.data import ROOT, write_json

FAMILIES=["naive_bayes","knn","logistic_regression","svm","decision_tree","random_forest"]
def request(base,path,payload=None):
    req=urllib.request.Request(base+path,data=json.dumps(payload).encode() if payload is not None else None,
                              headers={"Content-Type":"application/json"})
    t=time.perf_counter()
    with urllib.request.urlopen(req,timeout=30) as response:
        data=json.load(response); assert response.status==200
    return (time.perf_counter()-t)*1000,data

def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    base=f"http://127.0.0.1:{port}/api/v1"
    proc=subprocess.Popen([sys.executable,"-m","uvicorn","backend.app.main:app","--host","127.0.0.1","--port",str(port)],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for _ in range(80):
            try:
                _,health=request(base,"/health");break
            except OSError:time.sleep(.25)
        else:raise RuntimeError("Backend failed to start")
        assert health["test_locked"]
        suites={
            "search_gold":("/search",{"query":"đăng ký học phần","mode":"post_and_comment","top_k":10}),
            "search_predicted_lr":("/search",{"query":"đăng ký học phần","top_k":10,"label_source":"predicted","prediction_model_id":"logistic_regression"}),
            "post_six_families":("/predict/post",{"text":"Cho mình hỏi khi nào đăng ký học kỳ hè?","model_ids":FAMILIES,"task_ids":["post_topic","post_sentiment","post_spam"]}),
            "comment_six_families":("/predict/comment",{"text":"Bạn kiểm tra thông báo trên cổng đào tạo nhé","parent_text":"Khi nào đăng ký học kỳ hè?","model_ids":FAMILIES,"task_ids":["comment_role","comment_sentiment","comment_spam"]})}
        report={"stage":"validation_only","dataset_version":health["dataset_version"],"selected_runs":health["selected_runs"],
                "environment":{"platform":platform.system(),"processor":platform.machine(),"python":platform.python_version(),"sklearn":sklearn.__version__},
                "warmup_requests_per_suite":3,"measured_requests_per_suite":30,"suites":{}}
        for name,(path,payload) in suites.items():
            for _ in range(3):request(base,path,payload)
            times=[];statuses=Counter();last={}
            for _ in range(30):
                elapsed,res=request(base,path,payload);times.append(elapsed);last=res
                if path=="/search":
                    statuses["ok" if not res["errors"] else "unavailable"]+=1
                    assert len({r["post_id"] for r in res["results"]})==len(res["results"])
                else:
                    statuses.update(x["status"] for x in res["predictions"])
            r={"p50_ms":round(float(np.percentile(times,50)),2),"p95_ms":round(float(np.percentile(times,95)),2),
               "max_ms":round(max(times),2),"statuses":dict(statuses),"target_ms":1000 if path=="/search" else 3000}
            r["target_p95_met"]=r["p95_ms"]<r["target_ms"]
            if path!="/search":
                r["actual_ok_families"]=sorted({x["model_id"] for x in last["predictions"] if x["status"]=="ok"})
                r["all_six_available"]=len(r["actual_ok_families"])==6
            report["suites"][name]=r
            print(name,r,flush=True)
        report["limitation"]="Six families requested; only verified local artifacts contribute successful predictions. Cannot claim all-six latency until all six are available."
        write_json(ROOT/"reports/backend_b/B12_BENCHMARK.json",report)
    finally:
        proc.terminate();proc.wait(timeout=10)

if __name__=="__main__":main()
