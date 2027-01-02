import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { join } from "node:path";
import { test } from "node:test";
import { fixtureResponse, identity, modelIds, postTasks } from "./fixtures/playground.mjs";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright-core");
const baseUrl = process.env.PLAYGROUND_TEST_URL ?? "http://127.0.0.1:4179";

async function openPlayground(t, viewport = { width: 1440, height: 960 }) {
  const browser = await chromium.launch({ executablePath: process.env.PLAYGROUND_TEST_CHROMIUM });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport });
  page.setDefaultTimeout(7000);
  const requests = [];
  await page.route("**/api/v1/**", async route => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (path.endsWith("/v5/predict") && request.method() === "POST") {
      const body = request.postDataJSON();
      requests.push(body);
      await route.fulfill({ json: fixtureResponse(body) });
    } else if (path.endsWith("/v5/models")) {
      const implementation = new URL(request.url()).searchParams.get("implementation");
      await route.fulfill({ json: { ...identity, selected_count: 0, items: [],
        ...(implementation ? {implementation, registry_profile:"v6_paired"} : {}),
      } });
    } else {
      await route.fulfill({ json: { status: "ok" } });
    }
  });
  await page.goto(`${baseUrl}/playground`, { waitUntil: "domcontentloaded" });
  await page.getByText(/TEST FIXTURE ONLY.*0\/36/).waitFor();
  return { page, requests };
}

async function compare(page) {
  await page.getByRole("button", { name: "Chạy so sánh" }).click();
  await page.getByRole("tab", { name: "Tất cả", selected: true }).waitFor();
}

test("shows observed metrics and keeps model provenance in the expanded row", async t => {
  const { page, requests } = await openPlayground(t);
  assert.ok(await page.getByRole("button", { name: "Chọn tất cả" }).isDisabled());
  await compare(page);
  const table = page.getByRole("table", { name: "Post Topic" });
  const forest = table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: "Random Forest" }) });
  assert.equal(await forest.getByRole("cell", { name: "80.00%", exact: true }).count(), 2);
  assert.equal(await page.getByText("Chưa hiệu chuẩn", { exact: true }).count(), 0);
  assert.ok(await forest.locator('[title="Xác suất chưa hiệu chuẩn"]').count() > 0);
  const toggle = forest.getByRole("button", { name: /Random Forest/ });
  assert.equal(await toggle.getAttribute("aria-expanded"), "false");
  const details = table.getByText("fixture", { exact: true });
  assert.equal(await details.isVisible(), false);
  await toggle.click();
  await details.waitFor();
  assert.equal(await table.getByText("fixture-random_forest", { exact: true }).count(), 0);
  assert.equal(await page.getByText(/fixture-release|fixture-split|fixture-cv/).count(), 0);
  assert.equal(await toggle.getAttribute("aria-expanded"), "true");
  await table.getByText("65.45%", { exact: true }).waitFor();
  await table.getByText("0%", { exact: true }).waitFor();
  assert.equal(await table.getByText("Accuracy CV", { exact: true }).count(), 0);
  assert.equal(await table.getByText("99.00%", { exact: true }).count(), 0);
  await toggle.click();
  await details.waitFor({ state: "hidden" });
  assert.equal(requests.length, 1);
});

test("all six result tabs reuse one prediction POST, including keyboard navigation", async t => {
  const { page, requests } = await openPlayground(t);
  const text = "Đầu vào kiểm thử";
  await page.getByRole("textbox", { name: "Văn bản cần dự đoán" }).fill(text);
  assert.ok(await page.getByRole("button", { name: "Chọn tất cả" }).isDisabled());
  await compare(page);
  const tabs = page.getByRole("tab");
  assert.deepEqual(await tabs.allTextContents(), ["Tất cả", "NB", "KNN", "SVM", "LR", "DT", "RF"]);
  await page.getByText("9/18 dự đoán thành công").waitFor();
  const all = page.getByRole("tab", { name: "Tất cả" });
  await all.focus();
  await all.press("ArrowLeft");
  const rf = page.getByRole("tab", { name: "RF", selected: true });
  assert.equal(await rf.evaluate(node => node === document.activeElement), true);
  await page.getByRole("tabpanel").getByText("Cao nhất trong 3 model có F1").first().waitFor();
  assert.equal(await page.getByText("Chưa hiệu chuẩn", { exact: true }).count(), 0);
  assert.ok(await page.getByRole("tabpanel", { name: "RF" }).locator('[title="Xác suất chưa hiệu chuẩn"]').count() > 0);
  await rf.press("Home");
  await all.press("ArrowRight");
  const nb = page.getByRole("tab", { name: "NB", selected: true });
  await nb.waitFor();
  await page.getByRole("tabpanel").getByText("3/6 model thành công", { exact: false }).first().waitFor();
  assert.equal(await page.getByRole("tabpanel").getByText("Cao nhất trong", { exact: false }).count(), 0);

  for (const [tab, expected] of [
    ["KNN", "Chưa sẵn sàng"], ["SVM", "Lỗi dự đoán"], ["LR", "API không trả kết quả"],
    ["DT", `Fixture · ${text}`], ["RF", `Fixture · ${text}`],
  ]) {
    await page.getByRole("tab", { name: tab }).click();
    await page.getByRole("tabpanel", { name: tab }).getByText(expected, { exact: true }).first().waitFor();
    assert.equal(requests.length, 1);
  }
  await all.click();
  await page.getByRole("tabpanel", { name: "Tất cả" }).getByRole("table").first().waitFor();
  assert.equal(requests.length, 1);
  assert.deepEqual(requests[0], {
    text, entity_type: "post", model_ids: modelIds,
    task_ids: postTasks, selection: "compare", include_explanation: false,
  });
  if (process.env.PLAYGROUND_TEST_SCREENSHOTS) {
    await page.getByRole("heading", { name: "Kết quả so sánh" }).evaluate(node => node.scrollIntoView());
    await page.screenshot({ path: join(process.env.PLAYGROUND_TEST_SCREENSHOTS, "playground-fixture-light.png") });
  }
});

test("form edits invalidate the previous run, with a new subset and context on rerun", async t => {
  const { page, requests } = await openPlayground(t);
  const controls = page.getByRole("group", { name: "Cấu hình lượt dự đoán" });
  for (const name of ["Naive Bayes", "KNN", "SVM", "Logistic Regression"]) {
    await controls.getByRole("button", { name: new RegExp(name) }).click();
  }
  await compare(page);
  assert.deepEqual(await page.getByRole("tab").allTextContents(), ["Tất cả", "DT", "RF"]);
  await page.getByRole("tab", { name: "RF" }).click();

  async function expectStale(requestCount) {
    await page.getByText(/Đầu vào hoặc lựa chọn đã đổi/).waitFor();
    assert.equal(await page.getByRole("tab").count(), 0);
    assert.equal(requests.length, requestCount);
  }

  await page.getByRole("textbox", { name: "Văn bản cần dự đoán" }).fill("Văn bản mới");
  await expectStale(1);
  await compare(page);
  assert.equal(await page.getByRole("tabpanel").getByText("Fixture · Văn bản mới", { exact: true }).count(), 6);
  await page.getByRole("button", { name: "Bình luận", exact: true }).click();
  await expectStale(2);
  await page.getByRole("textbox", { name: "Bình luận cần dự đoán" }).fill("Bình luận đang kiểm thử");
  await compare(page);
  await page.getByRole("heading", { name: "Comment Role" }).waitFor();
  await page.getByRole("textbox", { name: /Nội dung bài viết gốc/ }).fill("Bài viết gốc mới");
  await expectStale(3);
  await compare(page);
  assert.equal(requests[3].text, "Bình luận đang kiểm thử");
  assert.equal(requests[3].parent_text, "Bài viết gốc mới");
  await page.getByRole("group", { name: "Cấu hình lượt dự đoán" }).getByRole("button", { name: /Decision Tree/ }).click();
  await expectStale(4);
  await compare(page);
  assert.deepEqual(await page.getByRole("tab").allTextContents(), ["Tất cả", "RF"]);
  assert.deepEqual(requests[4].model_ids, ["random_forest"]);
  await page.getByText("Tùy chọn nâng cao", { exact: true }).click();
  await page.getByRole("checkbox", { name: /Giải thích NB\/KNN/ }).check();
  await expectStale(5);
});

test("mobile dark theme keeps tabs reachable and the table scroll within its region", async t => {
  const { page, requests } = await openPlayground(t, { width: 360, height: 800 });
  await page.getByRole("button", { name: "Đổi giao diện", exact: true }).click();
  assert.equal(await page.locator("html").evaluate(node => node.classList.contains("dark")), true);
  const text = page.getByRole("textbox", { name: "Văn bản cần dự đoán" });
  await text.fill("Đầu vào kiểm thử");
  assert.ok(await page.getByRole("button", { name: "Chọn tất cả" }).isDisabled());
  await compare(page);
  const all = page.getByRole("tab", { name: "Tất cả" });
  await all.press("End");
  const rf = page.getByRole("tab", { name: "RF", selected: true });
  const bounds = await rf.boundingBox();
  assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= 360);
  assert.equal(await rf.evaluate(node => getComputedStyle(node).backgroundColor), "rgb(149, 170, 255)");
  await page.getByRole("tabpanel", { name: "RF" }).getByRole("heading", { name: "Random Forest" }).waitFor();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  if (process.env.PLAYGROUND_TEST_SCREENSHOTS) {
    await page.getByRole("heading", { name: "Kết quả so sánh" }).evaluate(node => node.scrollIntoView());
    await page.screenshot({ path: join(process.env.PLAYGROUND_TEST_SCREENSHOTS, "playground-fixture-mobile-dark.png") });
  }
  await all.click();
  const tableRegion = page.getByRole("region", { name: "Post Topic" });
  assert.ok(await tableRegion.evaluate(node => node.scrollWidth > node.clientWidth));
  await tableRegion.getByRole("button", { name: "Xem chi tiết · Random Forest" }).click();
  await tableRegion.getByText("fixture", { exact: true }).waitFor();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert.equal(requests.length, 1);
});

test("switching implementation invalidates results, requests new model and shows paired metrics", async t => {
  const { page, requests } = await openPlayground(t);
  await compare(page);
  const selector = page.getByRole("group", {name:"Cách cài đặt mô hình"});
  await selector.getByRole("button",{name:"Tự cài đặt",exact:true}).click();
  assert.equal(await selector.getByRole("button",{name:"Tự cài đặt",exact:true}).getAttribute("aria-pressed"),"true");
  await page.getByText(/Đầu vào hoặc lựa chọn đã đổi/).waitFor();
  assert.equal(await page.getByRole("tab").count(),0);
  assert.equal(requests.length,1);
  await compare(page);
  assert.equal(requests[1].implementation,"manual");
  const result = page.getByRole("region",{name:"Kết quả so sánh"});
  assert.equal(await result.getByText("Tự cài đặt",{exact:true}).count(),1);
  const table = page.getByRole("table",{name:"Post Topic"});
  assert.ok(await table.getByRole("cell",{name:"52.00%",exact:true}).count()>0);
  const forest = table.getByRole("row").filter({has:page.getByRole("rowheader",{name:"Random Forest"})});
  const cells = forest.getByRole("cell");
  assert.equal(await cells.nth(2).innerText(),"52.00%"); // Accuracy, not prediction score.
  assert.ok((await cells.nth(3).innerText()).startsWith("52.00%"));
  await page.getByRole("button",{name:"Bình luận",exact:true}).click();
  await page.getByText("Bản đối chứng chỉ dùng nội dung bình luận, không dùng bài viết gốc.",{exact:true}).waitFor();
  assert.equal(await page.getByRole("textbox",{name:/Nội dung bài viết gốc/}).count(),0);
  await selector.getByRole("button",{name:"Gọi thư viện",exact:true}).click();
  await compare(page);
  assert.equal(requests[2].implementation,"library");
  assert.equal(requests[2].entity_type,"comment");
  assert.equal("parent_text" in requests[2],false);
  assert.ok(await page.getByRole("table",{name:"Comment Role"}).getByRole("cell",{name:"68.00%",exact:true}).count()>0);
  await selector.getByRole("button",{name:"Đã tối ưu",exact:true}).click();
  await page.getByRole("textbox",{name:/Nội dung bài viết gốc/}).waitFor();
});
