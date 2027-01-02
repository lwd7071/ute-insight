"use client";

import { useState } from "react";
import { datasetLabel } from "../../components/V5ModelComparison";
import { ImplementationSelector, implementationLabel } from "../../components/ImplementationSelector";
import { compareSearch, type ModelSearchHit, type ModelSearchResponse, type ModelSearchLists, type ModelImplementation } from "../../lib/apiClient";

const MODELS = [{id:"naive_bayes",label:"NB"},{id:"knn",label:"KNN"},{id:"logistic_regression",label:"LR"},
  {id:"svm",label:"SVM"},{id:"decision_tree",label:"DT"},{id:"random_forest",label:"RF"}];
const PROMPTS = ["Nhập môn lập trình", "Đăng ký học phần học kỳ hè", "Điểm rèn luyện"];
const tabs = [{id:"baseline",label:"TF-IDF"},...MODELS];
const surface = "rounded-2xl border border-light-outline-variant/40 dark:border-dark-outline-variant/40 bg-light-surface-container-low dark:bg-dark-surface-container-low";
const muted = "text-light-on-surface-variant dark:text-dark-on-surface-variant";
type Mode = "post_and_comment" | "post_only" | "comment_only";
type Judgments = Record<string,boolean>;
function hitKey(r:ModelSearchHit) {return r.doc_type+"/"+r.doc_id;}
function hits(list:ModelSearchLists) {return [...list.post,...list.comment];}

function Hit({item,rank,judgments,onJudge}:{item:ModelSearchHit;rank:number;judgments:Judgments;onJudge:(key:string,value:boolean)=>void}) {
  const key=hitKey(item);
  return <article className={surface+" p-4 flex flex-col gap-2.5"}>
    <div className="flex flex-wrap justify-between items-center gap-2">
      <div className="flex flex-wrap items-center gap-2 text-xs"><strong>#{rank}</strong><span>{item.doc_type==="post"?"Bài viết":"Bình luận"}</span><code className={muted}>{item.doc_id}</code></div>
      <span className="font-mono text-xs font-semibold">Điểm {item.relevance_score.toFixed(4)}</span>
    </div>
    <p className="whitespace-pre-wrap break-words text-sm leading-relaxed">{item.text}</p>
    <div className="flex gap-1.5 flex-wrap text-xs" aria-label="Nhãn gốc">
      {[item.labels.topic??item.labels.comment_role,item.labels.sentiment,`is_spam: ${item.labels.is_spam}`].filter(Boolean).map(x=><span key={x} className="rounded-full px-2.5 py-1 bg-light-surface-container dark:bg-dark-surface-container">{x}</span>)}
      <span className={muted+" self-center"}>Nhãn gốc</span>
    </div>
    {item.doc_type==="comment"&&item.parent_text&&<details className="rounded-lg p-2.5 bg-light-surface dark:bg-dark-surface text-xs"><summary className="cursor-pointer font-medium">Bài viết gốc · {item.post_labels.topic}</summary><p className="mt-2 whitespace-pre-wrap break-words leading-relaxed">{item.parent_text}</p></details>}
    <div className="flex flex-wrap justify-between items-center gap-2 text-xs">
      <span className={muted}>Cosine {item.cosine_score.toFixed(4)}{item.topic_affinity!=null&&" · Topic "+item.topic_affinity.toFixed(2)}</span>
      <div className="flex items-center gap-1" role="group" aria-label="Đánh giá mức liên quan">
        <button type="button" aria-pressed={judgments[key]===true} className={"rounded-lg px-2 py-1 "+(judgments[key]===true?"bg-green-700 text-white":"bg-light-surface dark:bg-dark-surface")} onClick={()=>onJudge(key,true)}>Liên quan</button>
        <button type="button" aria-pressed={judgments[key]===false} className={"rounded-lg px-2 py-1 "+(judgments[key]===false?"bg-red-700 text-white":"bg-light-surface dark:bg-dark-surface")} onClick={()=>onJudge(key,false)}>Không liên quan</button>
      </div>
    </div>
  </article>;
}

export default function SmartSearchPage() {
  const [input,setInput]=useState("");
  const [implementation,setImplementation]=useState<ModelImplementation>("optimized");
  const [stale,setStale]=useState(false);
  const [mode,setMode]=useState<Mode>("post_and_comment");
  const [topK,setTopK]=useState(5);
  const [hideSpam,setHideSpam]=useState(true);
  const [preferAnswers,setPreferAnswers]=useState(true);
  const [active,setActive]=useState("naive_bayes");
  const [result,setResult]=useState<ModelSearchResponse|null>(null);
  const [loading,setLoading]=useState(false);
  const [error,setError]=useState<string|null>(null);
  const [judgments,setJudgments]=useState<Judgments>({});
  const [submittedMode,setSubmittedMode]=useState<Mode>("post_and_comment");
  function invalidate() {
    if(result) setStale(true);
    setResult(null);setError(null);setJudgments({});
  }
  async function search(raw:string) {
    const query=raw.trim();if(!query||loading)return;
    setInput(query);setLoading(true);setError(null);setStale(false);setResult(null);setJudgments({});setActive("naive_bayes");setSubmittedMode(mode);
    try {
      const res=await compareSearch({query,top_k:topK,mode,filters:{hide_spam:hideSpam,prefer_answers:preferAnswers},label_source:"gold",model_ids:MODELS.map(m=>m.id), ...(implementation!=="optimized"?{implementation}:{})});
      if(res.ok&&res.data) {
        const matches=(res.data.implementation??"optimized")===implementation &&
          res.data.models.every(m=>(m.implementation??"optimized")===implementation);
        if(matches)setResult(res.data);else setError("Backend không trả đúng cách cài đặt đã chọn.");
      } else setError("Không truy xuất được dữ liệu hoặc mô hình. Hãy kiểm tra backend rồi thử lại.");
    } finally {setLoading(false);}
  }
  const selected=result?.models.find(m=>m.model_id===active);
  const current=active==="baseline"?result?.baseline:selected?.results;
  const available=result?.models.filter(m=>m.status==="ok").length??0;
  const judge=(key:string,value:boolean)=>setJudgments(old=>({...old,[key]:value}));
  return <div className="max-w-6xl mx-auto flex flex-col gap-5">
    <header><h1 className="font-headline text-3xl font-bold">Smart Search</h1></header>
    <form className={surface+" p-4 flex flex-col gap-3"} onSubmit={e=>{e.preventDefault();void search(input);}}>
      <ImplementationSelector value={implementation} disabled={loading} onChange={value=>{setImplementation(value);invalidate();}}/>
      <label className="text-sm font-medium" htmlFor="search-query">Tìm bài viết và bình luận</label>
      <div className="flex gap-2"><input id="search-query" className="min-w-0 flex-1 rounded-xl px-3 py-3 bg-light-surface dark:bg-dark-surface border border-light-outline-variant dark:border-dark-outline-variant" value={input} disabled={loading} maxLength={1000} onChange={e=>{setInput(e.target.value);invalidate();}} placeholder="Ví dụ: học môn nhập môn lập trình thế nào?" /><button type="submit" disabled={!input.trim()||loading} className="rounded-xl px-4 bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary font-semibold disabled:opacity-50">{loading?"Đang tìm…":"Tìm kiếm"}</button></div>
      <div className="flex flex-wrap gap-2">{PROMPTS.map(p=><button type="button" key={p} disabled={loading} onClick={()=>void search(p)} className="rounded-full px-3 py-1.5 text-xs bg-light-surface-container dark:bg-dark-surface-container">{p}</button>)}</div>
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <div className="flex gap-1 rounded-lg bg-light-surface-container dark:bg-dark-surface-container p-1" role="group" aria-label="Nguồn">
          {([{value:"post_and_comment",text:"Tất cả"},{value:"post_only",text:"Bài viết"},{value:"comment_only",text:"Bình luận"}] as const).map(x=><button type="button" disabled={loading} aria-pressed={mode===x.value} key={x.value} onClick={()=>{if(mode!==x.value){setMode(x.value);invalidate();}}} className={"rounded-md px-3 py-1.5 "+(mode===x.value?"bg-light-primary dark:bg-dark-primary text-light-on-primary dark:text-dark-on-primary":"")}>{x.text}</button>)}
        </div>
        <label>Top <select disabled={loading} value={topK} onChange={e=>{setTopK(Number(e.target.value));invalidate();}} className="rounded-lg bg-light-surface dark:bg-dark-surface px-2 py-1.5">{[3,5,10].map(n=><option key={n} value={n}>{n}</option>)}</select></label>
        <label className="flex gap-1.5 items-center"><input type="checkbox" checked={hideSpam} disabled={loading} onChange={e=>{setHideSpam(e.target.checked);invalidate();}}/>Ẩn spam</label>
        <label className="flex gap-1.5 items-center"><input type="checkbox" checked={preferAnswers} disabled={loading} onChange={e=>{setPreferAnswers(e.target.checked);invalidate();}}/>Ưu tiên trả lời</label>
      </div>
    </form>
    {stale&&!loading&&!error&&<p role="status" className={muted+" text-sm"}>Đầu vào hoặc lựa chọn đã đổi. Tìm lại để xem kết quả.</p>}
    {error&&<p role="alert" className={surface+" p-4"}>{error}</p>}
    {loading&&<p role="status" className={muted}>Đang xếp hạng bằng sáu mô hình…</p>}
    {result&&<section className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-headline text-xl font-semibold">Kết quả: {result.query}</h2>
        <span className="text-xs font-medium">{implementationLabel[result.implementation??"optimized"]} · {available}/6 mô hình · Top {result.top_k} mỗi loại · {datasetLabel(result.corpus_version)}</span>
      </div>
      <details className={muted+" text-xs"}><summary className="cursor-pointer">Cách xếp hạng và đánh giá</summary>
        <p className="mt-1">TF-IDF + cosine lấy tối đa 100 ứng viên mỗi loại. Sáu mô hình Topic xếp hạng lại trên cùng tập Train + Validation.</p>
        <p className="mt-1">Nhãn hiển thị là nhãn gốc. Đánh dấu liên quan để so sánh kết quả, không phải điểm đánh giá truy hồi độc lập.</p>
      </details>
      <div className="flex flex-wrap gap-1.5" role="group" aria-label="Chọn kết quả mô hình">
        {tabs.map(t=><button key={t.id} type="button" aria-pressed={active===t.id} onClick={()=>setActive(t.id)} className={"min-w-14 rounded-lg px-3 py-2 text-sm font-semibold "+(active===t.id?"bg-light-primary text-light-on-primary dark:bg-dark-primary dark:text-dark-on-primary":"bg-light-surface-container dark:bg-dark-surface-container")}>{t.label}</button>)}
      </div>
      <div className={surface+" p-3 overflow-x-auto"}>
        <table className="w-full text-sm min-w-[500px] text-left"><thead><tr><th className="p-2">Model</th><th className="p-2">Topic truy vấn</th><th className="p-2">Đã đánh giá</th><th className="p-2">Tỷ lệ liên quan*</th></tr></thead>
          <tbody>{tabs.map(t=>{const m=result.models.find(m=>m.model_id===t.id);const list=t.id==="baseline"?result.baseline:m?.results;const all=list?hits(list):[];const judged=all.filter(r=>hitKey(r) in judgments).length;const relevant=all.filter(r=>judgments[hitKey(r)]===true).length;return <tr key={t.id} className={"border-t border-light-outline-variant/30 dark:border-dark-outline-variant/30 "+(active===t.id?"font-semibold":"")}><th className="p-2"><button type="button" onClick={()=>setActive(t.id)} className="underline underline-offset-2">{t.label}</button></th><td className="p-2">{t.id==="baseline"?"—":m?.status==="ok"?m.query_topic:"Chưa sẵn sàng"}</td><td className="p-2 tabular-nums">{judged}/{all.length}</td><td className="p-2 tabular-nums">{all.length>0&&judged===all.length?(100*relevant/all.length).toFixed(0)+"%":"—"}</td></tr>})}</tbody>
        </table><p className={muted+" text-xs px-2 mt-1"}>* Tỷ lệ liên quan trên danh sách đã trả về, chỉ hiện khi đánh giá đủ; không phải benchmark chung.</p>
      </div>
      {active!=="baseline"&&selected?.status!=="ok"?<p className="text-sm">{selected?.error??"Mô hình chưa sẵn sàng."}</p>:current&&<>
        <div className="flex flex-wrap gap-2 justify-between items-center"><h3 className="font-semibold">{tabs.find(t=>t.id===active)?.label} {selected?.query_topic&&"· "+selected.query_topic}</h3><span className={muted+" text-xs"}>{active==="baseline"?"TF-IDF thuần":implementationLabel[result.implementation??"optimized"]+" · "+(datasetLabel(selected?.model_version)??"")}</span></div>
        <div className={submittedMode==="post_and_comment"?"grid lg:grid-cols-2 gap-4":"grid gap-4"}>
          {(["post","comment"] as const).filter(kind=>submittedMode==="post_and_comment"||submittedMode===kind+"_only").map(kind=><section key={kind} className="min-w-0 flex flex-col gap-3"><h4 className="font-semibold">{kind==="post"?"Bài viết":"Bình luận"} · {current[kind].length}</h4>{current[kind].length===0?<p className={muted+" text-sm"}>Không tìm thấy kết quả phù hợp.</p>:current[kind].map((item,i)=><Hit key={hitKey(item)} item={item} rank={i+1} judgments={judgments} onJudge={judge}/>)}</section>)}
        </div>
      </>}
    </section>}
  </div>;
}
