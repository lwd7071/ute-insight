"""B10/B11 Validation-only HTTP views over the shared registry and inference."""
from collections import Counter
import csv
import io
from typing import Any, Literal
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field, model_validator
from ml.registry.registry import RegistryError, confined
from .schemas import (ModelId, TaskId, Entity, PredictRequest, PredictResponse,
                      RequestModel, ApiError, SearchRequest, SearchLabelRun)
from .search_labels import LabelsUnavailable

router = APIRouter(prefix="/api/v1")
class Page(BaseModel):
    dataset_version: str
    stage: Literal["validation_only"] = "validation_only"
    test_locked: Literal[True] = True
    items: list[dict[str, Any]]
    total: int
    offset: int = 0
    limit: int
    issues: list[ApiError] = Field(default_factory=list)

class RunDetail(BaseModel):
    dataset_version: str
    stage: Literal["validation_only"] = "validation_only"
    run: dict[str, Any]

class Analytics(BaseModel):
    dataset_version: str
    label_source: Literal["gold", "predicted"]
    label_policy: str
    label_runs: dict[TaskId, SearchLabelRun] = Field(default_factory=dict)
    visible_counts: dict[str, int] = Field(default_factory=dict)
    labels: dict[str, dict[str, int]] = Field(default_factory=dict)
    errors: list[ApiError] = Field(default_factory=list)

class PredictOptions(RequestModel):
    model_ids: list[ModelId] = Field(min_length=1,max_length=6)
    selection: Literal["compare","best"] = "compare"
    include_explanation: bool = False

class EntityPrediction(PredictOptions):
    text: str = Field(min_length=1,max_length=10000)
    task_ids: list[TaskId] = Field(min_length=1,max_length=6)
    parent_text: str | None = Field(default=None,max_length=10000)

class ThreadPrediction(PredictOptions):
    post_text: str = Field(min_length=1,max_length=10000)
    comments: list[str] = Field(max_length=100)
    @model_validator(mode="after")
    def check_limits(self):
        if any(not c.strip() or len(c)>10000 for c in self.comments) or len(self.post_text)+sum(map(len,self.comments))>200000:
            raise ValueError("Thread exceeds input limits.")
        return self

class BatchRow(RequestModel):
    text: str = Field(min_length=1,max_length=10000)
    parent_text: str | None = Field(default=None,max_length=10000)

class BatchPrediction(PredictOptions):
    entity_type: Entity
    task_ids: list[TaskId] = Field(min_length=1,max_length=6)
    items: list[BatchRow] = Field(min_length=1,max_length=50)
    @model_validator(mode="after")
    def check_limits(self):
        if sum(len(x.text)+len(x.parent_text or "") for x in self.items)>200000:
            raise ValueError("Batch exceeds input limits.")
        return self

class BatchResponse(BaseModel):
    request_id: str
    dataset_version: str
    entity_type: Entity
    items: list[PredictResponse]

class ThreadResponse(BaseModel):
    request_id: str
    dataset_version: str
    post: PredictResponse
    comments: list[PredictResponse]

def registry(request):
    return request.app.state.prediction.registry

def page(request, items, limit, offset, issues=None):
    return Page(dataset_version=registry(request).protocol["dataset_version"],items=items[offset:offset+limit],
                total=len(items),limit=limit,offset=offset,issues=issues or [])

def public_run(m):
    # Registry already validates identity/checksums. Never publish raw paths or environment.
    fields=("run_id","model_id","task_id","owner","status","mode","model_version","dataset_version",
            "split_version","cv_version","dictionary_version","dictionary_sha256","preprocess_version",
            "artifact_sha256","feature_version","feature_id","teencode_enabled","context_required",
            "low_signal","imbalance_policy","seed","labels","hyperparameters","score_type","metrics",
            "created_at","selection_status","fallback_run_id")
    return {k:m[k] for k in fields if k in m}

def get_run(request, run_id):
    try:
        return registry(request).metadata(run_id)
    except RegistryError:
        raise HTTPException(404,"Run not found.")

def runs(request, model_id=None, task_id=None, selected_only=False):
    rows=registry(request).list_runs(model_id=model_id,task_id=task_id)
    return [public_run(m) for m in rows if not selected_only or m["selection_status"]=="provisional"]

@router.get("/models", response_model=Page)
def models(request: Request, model_id: ModelId | None=None, task_id: TaskId | None=None,
           limit: int=Query(50,ge=1,le=200),offset: int=Query(0,ge=0)):
    r=registry(request)
    rows=[x for x in r.coverage() if (model_id is None or x["model_id"]==model_id)
          and (task_id is None or x["task_id"]==task_id)]
    return page(request,rows,limit,offset,r.index()["issues"])

@router.get("/models/{run_id}",response_model=RunDetail)
def model_detail(run_id:str,request:Request):
    m=get_run(request,run_id)
    return RunDetail(dataset_version=m["dataset_version"],run=public_run(m))

@router.get("/experiments",response_model=Page)
def experiments(request:Request, model_id:ModelId|None=None,task_id:TaskId|None=None,
                selected_only:bool=False,mode:Literal["cv","validation"]|None=None,
                limit:int=Query(50,ge=1,le=200),offset:int=Query(0,ge=0)):
    rows=[m for m in runs(request,model_id,task_id,selected_only) if mode is None or m["mode"]==mode]
    return page(request,rows,limit,offset,registry(request).index()["issues"])

def evaluations(request,model_id=None,task_id=None,run_id=None,selected_only=False):
    if run_id is not None:
        get_run(request,run_id)
    rows=[]
    for m in runs(request,model_id,task_id,selected_only):
        if (run_id is None or m["run_id"]==run_id) and m["mode"]=="validation" and m["status"]=="completed" and m["metrics"].get("validation") is not None:
            rows.append({**m,"split":"validation","metrics":m["metrics"]["validation"]})
    return rows

@router.get("/evaluation",response_model=Page)
def evaluation(request:Request,model_id:ModelId|None=None,task_id:TaskId|None=None,run_id:str|None=None,
               split:Literal["validation"]="validation",selected_only:bool=False,
               limit:int=Query(50,ge=1,le=200),offset:int=Query(0,ge=0)):
    return page(request,evaluations(request,model_id,task_id,run_id,selected_only),limit,offset)

@router.get("/evaluation/{run_id}/errors",response_model=Page)
def errors(run_id:str, request:Request, limit:int=Query(50,ge=1,le=200),offset:int=Query(0,ge=0)):
    r=registry(request); m=get_run(request,run_id)
    if m["mode"]!="validation" or m["status"]!="completed":
        raise HTTPException(404,"Validation errors unavailable.")
    corpus=request.app.state.corpus
    entity=r.tasks[m["task_id"]]["entity"]; target=r.tasks[m["task_id"]]["target"]
    labels=set(m["labels"]); rows=[]
    try:
        path=confined(r.model_root/m["model_id"]/m["task_id"]/run_id/"predictions.csv",r.root)
        with path.open(encoding="utf-8-sig",newline="") as f:
            for x in csv.DictReader(f):
                if x.get("split")!="validation":
                    continue
                record=corpus.details.get((entity,x["entity_id"]))
                if not record or record.split!="validation" or record.post_id!=x["post_id"] or getattr(record,target)!=x["true_label"] or x["predicted_label"] not in labels:
                    raise ValueError("Invalid prediction provenance")
                if x["true_label"]==x["predicted_label"]:
                    continue
                rows.append({"entity_id":record.id,"post_id":record.post_id,"entity":entity,"split":"validation",
                             "text_clean":record.text_clean,"true_label":x["true_label"],"predicted_label":x["predicted_label"],
                             "run_id":run_id,"model_id":m["model_id"],"task_id":m["task_id"]})
    except (OSError,ValueError,KeyError,RegistryError):
        raise HTTPException(404,"Verified Validation error rows unavailable.")
    return page(request,rows,limit,offset)

@router.get("/analytics",response_model=Analytics)
def analytics(request:Request,label_source:Literal["gold","predicted"]="gold",prediction_model_id:ModelId|None=None):
    c=request.app.state.corpus
    service=request.app.state.search
    req=SearchRequest(query="",label_source=label_source,prediction_model_id=prediction_model_id)
    try:
        labels,provenance,policy=service._labels(req)
    except LabelsUnavailable:
        return Analytics(dataset_version=c.version,label_source=label_source,label_policy=prediction_model_id or "best_per_task_validation",
                         errors=[ApiError(code="predicted_labels_unavailable",message="Verified predicted labels unavailable.")])
    counts={}
    for task,spec in registry(request).tasks.items():
        counts[task]={k:0 for k in spec["labels"]}
        for row in c.records:
            if row.entity==spec["entity"]:
                counts[task][getattr(labels[(row.entity,row.id)],spec["target"])]+=1
    return Analytics(dataset_version=c.version,label_source=label_source,label_policy=policy,label_runs=provenance,
                     visible_counts=dict(Counter(row.entity for row in c.records)),labels=counts)

def predict_entity(request, entity, body):
    args=body.model_dump()
    if entity=="post" and args.get("parent_text") is not None:
        raise HTTPException(422,"Post cannot use parent text.")
    return request.app.state.prediction.predict(PredictRequest(entity_type=entity,**args))

@router.post("/predict/post",response_model=PredictResponse)
def predict_post(body:EntityPrediction,request:Request):
    return predict_entity(request,"post",body)

@router.post("/predict/comment",response_model=PredictResponse)
def predict_comment(body:EntityPrediction,request:Request):
    return predict_entity(request,"comment",body)

@router.post("/predict/thread",response_model=ThreadResponse)
def predict_thread(body:ThreadPrediction,request:Request):
    options=body.model_dump(exclude={"post_text","comments"})
    service=request.app.state.prediction; r=service.registry
    def predict(entity,text,parent=None):
        tasks=[t for t,s in r.tasks.items() if s["entity"]==entity]
        return service.predict(PredictRequest(entity_type=entity,text=text,parent_text=parent,task_ids=tasks,**options))
    return ThreadResponse(request_id=uuid4().hex,dataset_version=r.protocol["dataset_version"],
                          post=predict("post",body.post_text),comments=[predict("comment",c,body.post_text) for c in body.comments])

@router.post("/predict/batch",response_model=BatchResponse)
def predict_batch(body:BatchPrediction,request:Request):
    service=request.app.state.prediction
    options=body.model_dump(exclude={"items"})
    if body.entity_type=="post" and any(x.parent_text is not None for x in body.items):
        raise HTTPException(422,"Post cannot use parent text.")
    return BatchResponse(request_id=uuid4().hex,dataset_version=service.registry.protocol["dataset_version"],
                         entity_type=body.entity_type,items=[service.predict(PredictRequest(**options,**x.model_dump())) for x in body.items])

@router.get("/exports/evaluation")
def export_evaluation(request:Request,format:Literal["csv","json"]="json",model_id:ModelId|None=None,
                      task_id:TaskId|None=None,selected_only:bool=False,split:Literal["validation"]="validation"):
    rows=evaluations(request,model_id,task_id,None,selected_only)
    version=registry(request).protocol["dataset_version"]
    if format=="json":
        return {"dataset_version":version,"stage":"validation_only","test_locked":True,"items":rows,"total":len(rows)}
    output=io.StringIO()
    fields=["dataset_version","run_id","model_id","task_id","model_version","split","selection_status","accuracy","macro_f1","macro_precision","macro_recall"]
    writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader()
    for m in rows:
        writer.writerow({k:m.get(k,m["metrics"].get(k)) for k in fields})
    return Response(output.getvalue(),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=evaluation_validation.csv"})
