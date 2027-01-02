import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright-core");
const baseUrl = process.env.PLAYGROUND_TEST_URL ?? "http://127.0.0.1:4179";

function fixture(request, mismatched=false) {
  const implementation = request.implementation ?? "optimized";
  const actual = mismatched ? "optimized" : implementation;
  const makeHit = (type, text) => ({
    doc_id: type+"1", post_id:"P0001", split:"validation", doc_type:type,
    text, labels:{topic:"study",sentiment:"neutral",is_spam:"0"},
    post_labels:{topic:"study",sentiment:"neutral",is_spam:"0"},
    relevance_score:.72, cosine_score:.7, topic_affinity:.8,
  });
  return { query:request.query, implementation:actual, corpus_version:"v6-fixture", corpus_counts:{post:3,comment:4}, candidate_counts:{post:2,comment:2}, label_source:"gold", top_k:request.top_k, test_locked:true,
    baseline:{post:[makeHit("post","TF-IDF fixture post")],comment:[makeHit("comment","TF-IDF fixture comment")]},
    models:request.model_ids.map(model_id=>({model_id,implementation:actual,status:"ok",query_topic:"study",model_version:"v6-fixture-"+actual,
      results:{post:[makeHit("post",actual+" fixture post")],comment:[makeHit("comment",actual+" fixture comment")]}})),
  };
}

test("mode selector reruns actual search endpoint with implementation, rejects mismatch and keeps lexical baseline", async t=>{
  const browser=await chromium.launch({executablePath:process.env.PLAYGROUND_TEST_CHROMIUM});
  t.after(()=>browser.close());
  const page=await browser.newPage({viewport:{width:1440,height:960}});
  page.setDefaultTimeout(10000);
  const requests=[];
  let mismatched=false;
  await page.route("**/api/v1/**",async route=>{
    const request=route.request();
    if(new URL(request.url()).pathname.endsWith("/v5/model-search")){
      const body=request.postDataJSON();requests.push(body);
      await route.fulfill({json:fixture(body,mismatched)});
    }else await route.fulfill({json:{status:"ok"}});
  });
  const hydrated=page.waitForResponse(response=>response.url().endsWith("/health"));
  await page.goto(baseUrl+"/search",{waitUntil:"domcontentloaded"});
  await hydrated;
  const input=page.getByRole("textbox",{name:"Tìm bài viết và bình luận"});
  await input.fill("đăng ký môn");
  await page.getByRole("button",{name:"Tìm kiếm",exact:true}).click();
  await page.getByText("optimized fixture post",{exact:true}).waitFor();
  const selector=page.getByRole("group",{name:"Cách cài đặt mô hình"});
  await selector.getByRole("button",{name:"Gọi thư viện",exact:true}).click();
  await page.getByText("Đầu vào hoặc lựa chọn đã đổi. Tìm lại để xem kết quả.",{exact:true}).waitFor();
  assert.equal(await page.getByText("optimized fixture post",{exact:true}).count(),0);
  assert.equal(requests.length,1);
  await page.getByRole("button",{name:"Tìm kiếm",exact:true}).click();
  await page.getByText("library fixture post",{exact:true}).waitFor();
  assert.equal(requests[1].implementation,"library");
  assert.equal(requests[1].query,"đăng ký môn");
  const tabs=page.getByRole("group",{name:"Chọn kết quả mô hình"});
  assert.equal(await tabs.getByRole("button").count(),7);
  await tabs.getByRole("button",{name:"TF-IDF",exact:true}).click();
  await page.getByText("TF-IDF fixture post",{exact:true}).waitFor();
  await selector.getByRole("button",{name:"Tự cài đặt",exact:true}).click();
  await page.getByRole("button",{name:"Tìm kiếm",exact:true}).click();
  await page.getByText("manual fixture post",{exact:true}).waitFor();
  assert.equal(requests[2].implementation,"manual");
  await selector.getByRole("button",{name:"Gọi thư viện",exact:true}).click();
  mismatched=true;
  await page.getByRole("button",{name:"Tìm kiếm",exact:true}).click();
  await page.getByRole("alert").getByText("Backend không trả đúng cách cài đặt đã chọn.").waitFor();
  assert.equal(await page.getByText("optimized fixture post",{exact:true}).count(),0);
});
