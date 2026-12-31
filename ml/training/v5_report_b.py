"""Render aggregate Member B V5 experiment report; no corpus or Test reads."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from statistics import mean

from ml.preprocessing.data import ROOT, digest, write_csv, write_json
from ml.training.data import require
from ml.training.v5_logistic_svm_b import MODELS, rank, choose

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def pct(x):
    return f"{100*x:.2f}%"

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=ROOT/"artifacts/public_v5_b/run_20270101")
    ap.add_argument("--report",type=Path,default=ROOT/"reports/models_b/v5_public")
    args=ap.parse_args()
    out,report=args.output.resolve(),args.report.resolve()
    freeze=load(out/"freeze.json")
    plan=freeze["plan"]
    records=load(report/"validation_report.json")["results"]
    require(len(records)==12 and not plan["test_evaluated"],"Incomplete or invalid run")
    trials=[]; class_rows=[]; ablation=[]; selections=[]
    for r in records:
        model,task=r["model_id"],r["task_id"]
        d=load(out/f"cv_{model}_{task}.json")
        lookup={t["candidate_id"]:t for t in d["trials"]}
        require(len(d["trials"])<=plan["max_trials_per_pair"],"Trial budget exceeded")
        non_fallback=[t for t in d["trials"] if any(s!="context_fallback" for s in t["stages"])]
        require(choose(non_fallback)["candidate_id"]==d["selected"],"Selection not best eligible CV")
        for t in d["trials"]:
            for f in t["runs"]:
                require(f["synthetic_held"]==0 and f["fold"] in (0,1,2),"CV heldout invalid")
                m=f["metrics"]
                trials.append({"model_id":model,"task_id":task,"candidate_id":t["candidate_id"],"fold":f["fold"],
                               "macro_f1":m["macro_f1"],"accuracy":m["accuracy"],"macro_precision":m["macro_precision"],
                               "macro_recall":m["macro_recall"],"weighted_f1":m["weighted_f1"],
                               "real_fit":f["real_fit"],"synthetic_fit":f["synthetic_fit"],
                               "synthetic_ineligible_excluded":f["synthetic_ineligible_excluded"],
                               "evaluation_count":m["evaluation_count"],"feature_dimension":m["feature_dimension"],
                               "fit_time_ms":m["fit_time_ms"],"evaluation_batch_ms":m["evaluation_batch_ms"],
                               "iterations":json.dumps(f["iterations"]),"converged":f["converged"]})
            for stage in t["stages"]:
                if stage in ("feature_ablation","tcn_word_control","teencode_ablation","context_ablation","synthetic_dose"):
                    c=t["candidate"]
                    ablation.append({"model_id":model,"task_id":task,"stage":stage,"candidate_id":t["candidate_id"],
                                     "feature":c["feature"],"variant":c["variant"],"context":c["context"],
                                     "synthetic_percent":c["synthetic_percent"],"C":c["params"]["C"],
                                     "class_weight":c["params"]["class_weight"],"cv_macro_f1":t["cv_macro_f1"],
                                     "cv_std":t["cv_std"],"converged":t["converged"]})
        for role in ("v1_fixed","real","augmented","selected","context_fallback"):
            entry=r[role]
            if entry is None:
                continue
            v=entry["validation"]
            art=ROOT/entry["artifact_dir"]/"pipeline.joblib"
            require(v["feature_audit"]["status"]=="pass" and entry["reloaded_prediction_match"] and
                    digest(art)==entry["artifact_sha256"] and v["synthetic_held"]==0,"Invalid Validation artifact")
            for label, row in v["metrics"]["per_class"].items():
                class_rows.append({"model_id":model,"task_id":task,"role":role,"label":label,**row})
        e=r["selected"]
        selections.append({"model_id":model,"task_id":task,"candidate_id":e["candidate_id"],
                           **e["config"],"cv_macro_f1":e["cv_macro_f1"],"cv_std":e["cv_std"],
                           "validation_macro_f1":e["validation"]["metrics"]["macro_f1"],
                           "validation_accuracy":e["validation"]["metrics"]["accuracy"],
                           "artifact_dir":e["artifact_dir"],"artifact_sha256":e["artifact_sha256"],
                           "synthetic_fit":e["validation"]["synthetic_fit"],"test":None})
    write_csv(report/"cv_fold_metrics.csv",trials)
    write_csv(report/"ablation.csv",ablation)
    write_csv(report/"validation_per_class.csv",class_rows)
    write_json(report/"provisional_config_b_v5.json",{"status":"provisional_pending_team_freeze",
               "dataset_version":plan["dataset_version"],"release_sha256":plan["release_sha256"],
               "selection_rule":plan["selection_rule"],"test_enabled":False,"configurations":selections})
    unique=sum(len(load(out/f"cv_{r['model_id']}_{r['task_id']}.json")["trials"]) for r in records)
    outer_count=sum(len(set(r[k]["candidate_id"] for k in ("v1_fixed","real","augmented","selected","context_fallback") if r[k])) for r in records)
    frozen=mean(r["v1_fixed"]["validation"]["metrics"]["macro_f1"] for r in records)
    real=mean(r["real"]["validation"]["metrics"]["macro_f1"] for r in records)
    final=mean(r["selected"]["validation"]["metrics"]["macro_f1"] for r in records)
    improved=sum(r["selected"]["validation"]["metrics"]["macro_f1"]>r["v1_fixed"]["validation"]["metrics"]["macro_f1"]+1e-12 for r in records)
    augbetter=sum(r["augmented"]["validation"]["metrics"]["macro_f1"]>r["real"]["validation"]["metrics"]["macro_f1"]+1e-12 for r in records)
    augworse=sum(r["augmented"]["validation"]["metrics"]["macro_f1"]<r["real"]["validation"]["metrics"]["macro_f1"]-1e-12 for r in records)
    selected_synth=sum(r["selected"]["config"]["synthetic_percent"]>0 for r in records)
    start=datetime.fromtimestamp((out/"plan.json").stat().st_mtime,timezone.utc)
    end=datetime.fromtimestamp((report/"validation_report.json").stat().st_mtime,timezone.utc)
    elapsed=(end-start).total_seconds()
    lines=[
      "# Member B — Logistic Regression và Linear SVM trên V5 công khai",
      "",
      "## 1. Phạm vi và quy tắc",
      "",
      "12 cặp = 2 model × 6 nhiệm vụ. Dùng duy nhất release công khai V5: Train thật 1.241 post/5.624 comment, Validation thật 266 post/1.205 comment; pool synthetic 273 post/2.650 comment, sau giới hạn nhóm còn 272/1.088. Không mở, fit, tuning hoặc chấm tập Test. Không sửa dữ liệu, nhãn, split, fold hay cấu hình V1.",
      "",
      "V5 có văn bản rút gọn, split/Validation khác V1–V3 và một phần Validation từng thuộc Train trong các phiên bản trước. Vì vậy không lấy chênh lệch V1→V5 để khẳng định hiệu quả bổ sung dữ liệu. So sánh trong báo cáo dùng cùng V5 công khai; kết quả của Đông trên V5 nội bộ không phải benchmark trực tiếp. Synthetic chỉ dùng phía fit, nguồn được kiểm soát theo manifest nhưng chưa phải dữ liệu thu thập thật.",
      "",
      f"- Release SHA-256: `{plan['release_sha256']}`.",
      f"- Seed {plan['seed']}, 3 fold Train nhóm theo manifest, giới hạn {plan['max_trials_per_pair']} cấu hình/cặp.",
      "- Mỗi fold fit vocabulary, IDF và scaler chỉ trên Train của fold. Context chỉ thêm text bài cha; không dùng nhãn cha, ID, split hoặc target làm đặc trưng.",
      "- Chỉ seed teencode độc lập. Với tfidf_meta, trích metadata từ text V5 đã rút gọn; không khôi phục thông tin riêng tư đã bỏ.",
      "- Mô hình LR dùng L2 và lbfgs, SVM dùng LinearSVC (l2/squared_hinge); class_weight tính trong fold fit. Xử lý sparse CSR.",
      "- Synthetic dose 0/25/50/100% theo thứ tự công bố, giới hạn theo group, bỏ nhóm heldout. Riêng sentiment loại các synthetic không đủ điều kiện; không thay bằng mẫu tiếp theo. Validation chỉ dữ liệu thật.",
      f"- Môi trường thực tế: Python {plan['environment']['python']}, sklearn {plan['environment']['sklearn']}, NumPy {plan['environment']['numpy']}, SciPy {plan['environment']['scipy']}, joblib {plan['environment']['joblib']}. Phiên bản môi trường này được ghi rõ để tái lập, không mạo nhận khớp mọi dependency pin.",
      "",
      "## 2. Quá trình huấn luyện",
      "",
      "1. Đọc cấu hình V1 đã chọn, refit từ đầu trên V5. Không dùng lại trọng số hoặc vocabulary V1. Đây là đối chứng cấu hình cũ trên V5, không phải kết quả V1.",
      "2. Grid C ∈ {0,01; 0,1; 1; 10}, class_weight none/balanced trên Word TF-IDF. Chọn theo grouped CV Macro F1.",
      "3. Giữ tham số để so sánh BoW, Word TF-IDF, Char TF-IDF, Hybrid, Hybrid+Meta; TCN01/TCN02 Word TF-IDF cùng tham số (basic/teencode), so sánh teencode trên feature đã chọn.",
      "4. Với comment, đối chứng thêm/bỏ ngữ cảnh bài cha với cùng tham số. Chọn ứng viên Train thật tốt nhất rồi thử các liều synthetic đã công bố.",
      "5. Freeze đủ 12 lựa chọn dựa trên CV, lưu freeze.json trước mọi lượt outer Validation. Fallback không-context (nếu có) là đối chứng riêng, không thay ứng viên đã chọn. Sau đó fit lại và chấm các đối chứng/cấu hình đã khóa; không tuning lại từ điểm Validation.",
      "6. Kiểm tra hội tụ, hệ số hữu hạn, nhóm không giao nhau; kiểm tra độc lập vocabulary/IDF/scaler và reload artifact so sánh tất cả dự đoán Validation.",
      "",
      f"**Thực chạy:** {unique} cấu hình CV duy nhất × 3 = {unique*3} fit, {outer_count} lượt outer Validation duy nhất. Thời gian từ ghi kế hoạch đến xuất báo cáo tổng hợp: {elapsed/60:.2f} phút.",
      "",
      "## 3. Kết quả Macro F1",
      "",
      "| Model | Task | V1 config refit V5 | V5 real CV | V5 real Val | V5 aug CV | V5 aug Val | Selected CV | Selected Val | Accuracy Val | Dose |",
      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for r in records:
        a,b,c,d=(r[k] for k in ("v1_fixed","real","augmented","selected"))
        m=lambda e:e["validation"]["metrics"]["macro_f1"]
        lines.append(f"| {r['model_id']} | {r['task_id']} | {pct(m(a))} | {pct(b['cv_macro_f1'])} | {pct(m(b))} | {pct(c['cv_macro_f1'])} | {pct(m(c))} | {pct(d['cv_macro_f1'])} | {pct(m(d))} | {pct(d['validation']['metrics']['accuracy'])} | {d['config']['synthetic_percent']}% |")
    lines.extend(["",f"Trung bình Macro F1 trên cùng Validation V5: cấu hình V1 refit **{pct(frozen)}**, tuning Train thật **{pct(real)}**, cấu hình được chọn theo CV **{pct(final)}**. {improved}/12 cặp tăng so với V1 refit. Đối chứng thêm synthetic tăng Validation ở {augbetter}, giảm ở {augworse} và giữ nguyên ở {12-augbetter-augworse} cặp. CV chọn synthetic ở {selected_synth}/12 cặp.",
                  "", "Không thay đổi lựa chọn dựa vào Validation. Macro F1 là trung bình F1 từng lớp, cần xem cả support/recall, nhất là lớp positive của sentiment.",
                  "", "## 4. Cấu hình dự kiến (chưa freeze nhóm)", "",
                  "| Model | Task | C | Weight | Feature | Variant | Context | Synthetic % |",
                  "|---|---|---:|---|---|---|---|---:|"])
    for e in selections:
        lines.append(f"| {e['model_id']} | {e['task_id']} | {e['params']['C']} | {e['params']['class_weight'] or 'none'} | {e['feature']} | {e['variant']} | {e['context']} | {e['synthetic_percent']} |")
    lines.extend(["","## 5. Chi tiết lớp yếu và giới hạn", "",
                  "| Model | Task | Lớp positive support | Recall | F1 |","|---|---|---:|---:|---:|"])
    for r in records:
        if not r["task_id"].endswith("_sentiment"): continue
        p=r["selected"]["validation"]["metrics"]["per_class"]["positive"]
        lines.append(f"| {r['model_id']} | {r['task_id']} | {p['support']} | {pct(p['recall']) if p['recall'] is not None else 'N/A'} | {pct(p['f1']) if p['f1'] is not None else 'N/A'} |")
    lines.extend(["", "Điểm LR là xác suất chưa hiệu chuẩn; điểm SVM là margin, không phải % confidence. Không sử dụng Test làm cơ sở tinh chỉnh. V5 có cohort từng được train ở phiên bản trước: cần đánh giá độc lập trên dữ liệu mới sau khi nhóm freeze. Không tuyên bố kết quả cuối hoặc tự thay phiên bản corpus/backend.",
                  "", "## 6. Tái lập và bàn giao", "",
                  "Chạy từ repository đã đồng bộ main V5:", "", "```powershell",
                  "python -m ml.training.v5_logistic_svm_b", "python -m ml.training.v5_report_b", "```", "",
                  "Runner lưu checkpoint CV từng cặp. Nếu dừng giữa CV, dùng cùng kế hoạch và `--resume`. Không ghi đè report đã hoàn tất; chọn output/report mới cho thử nghiệm mới.",
                  "", "- [summary.csv](summary.csv): báo cáo so sánh cùng Validation V5.",
                  "- [cv_trials.csv](cv_trials.csv) và [cv_fold_metrics.csv](cv_fold_metrics.csv): toàn bộ cấu hình và điểm từng fold.",
                  "- [ablation.csv](ablation.csv): feature, TCN, context, synthetic đối chứng.",
                  "- [validation_per_class.csv](validation_per_class.csv), [validation_report.json](validation_report.json): class metrics, confusion matrices, độ trễ, kích thước/sha, kiểm chứng reload.",
                  "- [provisional_config_b_v5.json](provisional_config_b_v5.json): 12 cấu hình/run candidate, chưa phải team freeze.",
                  "", "Artifact .joblib, predictions và checkpoint chứa ID không được commit. Chỉ lưu local. Registry V1 giữ nguyên. Khi tích hợp V5 registry của nhóm, cần hỗ trợ metadata derived từ text công khai và lọc synthetic sentiment tương ứng; không nhập nhầm model V5 vào registry V1.", ""])
    (report/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"Verified {unique} CV configs / {len(trials)} fold metrics, {outer_count} Validation, 12 final selections; report {report}")

if __name__=="__main__":
    main()
