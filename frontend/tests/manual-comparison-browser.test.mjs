import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright-core");
const baseUrl = process.env.PLAYGROUND_TEST_URL ?? "http://127.0.0.1:4179";
const models = ["naive_bayes", "knn", "logistic_regression", "svm", "decision_tree", "random_forest"];
const tasks = ["post_topic", "post_sentiment", "post_spam", "comment_role", "comment_sentiment", "comment_spam"];

function fixture(ready) {
  return {
    status: ready ? "ready" : "unavailable", version: "fixture", split: "validation", test_locked: true,
    protocol_summary: "Fixture only", rows: ready ? models.flatMap(model => tasks.flatMap(task => ["library", "manual"].map(implementation => ({
      model, task, implementation,
      macro_f1: implementation === "library" ? .81 : .76,
      accuracy: .82, precision_macro: .71, recall_macro: .73,
      fit_seconds: .021, predict_seconds: .01, train_count: 100, validation_count: 10,
      labels: ["0", "1"], confusion_matrix: [[4, 1], [1, 4]],
      config: {seed: 42}, per_class: [{label:"0",precision:.8,recall:.8,f1:.8,support:5}],
    })))) : [],
  };
}

async function openEvaluation(t, ready, viewport = {width:1440,height:960}) {
  const browser = await chromium.launch({executablePath: process.env.PLAYGROUND_TEST_CHROMIUM});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport});
  page.setDefaultTimeout(9000);
  await page.route("**/api/v1/**", async route => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({json:path.endsWith("/manual-comparison") ? fixture(ready) :
      path.endsWith("/v5/models") ? {items: [], selected_count: 0, dataset_version: "fixture"} : {status: "ok"}});
  });
  const hydrated = page.waitForResponse(response => response.url().endsWith("/v5/models"));
  await page.goto(baseUrl + "/evaluation", {waitUntil:"domcontentloaded"});
  await hydrated;
  await page.getByRole("button", {name:"Tự cài đặt",exact:true}).click();
  return page;
}

test("switches all 36 cells and shows confusion matrix, timing and delta", async t=>{
  const page = await openEvaluation(t,true);
  const manual = page.getByRole("table",{name:"Tự cài đặt Macro F1"});
  await manual.waitFor();
  assert.equal(await manual.getByRole("cell",{name:"76.00%",exact:true}).count(),36);
  await page.getByRole("button",{name:"Gọi thư viện",exact:true}).click();
  const lib = page.getByRole("table",{name:"Gọi thư viện Macro F1"});
  await lib.waitFor();
  assert.equal(await lib.getByRole("cell",{name:"81.00%",exact:true}).count(),36);
  await page.getByRole("button",{name:"Đối chiếu",exact:true}).click();
  const compare = page.getByRole("table",{name:"Đối chiếu 36 cặp"});
  await compare.waitFor();
  assert.equal(await compare.getByText(/Δ -5.00/).count(),36);
  await page.getByRole("button",{name:"Macro Precision",exact:true}).click();
  assert.equal(await compare.getByText("TC: 71.00%",{exact:true}).count(),36);
  await page.getByRole("region",{name:"Confusion matrix Tự cài đặt"}).waitFor();
  assert.equal(await page.getByText("0.021 s",{exact:true}).count(),12);
  await page.getByRole("combobox",{name:"Nhiệm vụ"}).selectOption("comment_sentiment");
  await page.getByRole("combobox",{name:"Mô hình"}).selectOption("knn");
  await page.getByRole("heading",{name:"KNN · Tự cài đặt",exact:true}).waitFor();
  await page.getByRole("button",{name:"Đã tối ưu",exact:true}).click();
  await page.getByRole("table",{name:"Validation Macro F1",exact:true}).waitFor();
});

test("mobile unavailable result remains honest and scroll-safe",async t=>{
  const page = await openEvaluation(t,false,{width:360,height:800});
  await page.getByText("Chưa có kết quả đối chứng đầy đủ.",{exact:true}).waitFor();
  assert.equal(await page.getByRole("table").count(),0);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
});
