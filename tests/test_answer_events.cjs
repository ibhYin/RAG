// Run: node tests/test_answer_events.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

let source, rendered;
const requests = [];
class EventSource {
  constructor(url) { source = this; this.url = url; }
  close() { this.closed = true; }
  push(data) { this.onmessage({ data: JSON.stringify(data) }); }
}

const context = vm.createContext({
  window: { EventSource }, EventSource, convState: { epoch: 1 }, state: {},
  renderStreamingAnswer(text) { rendered = text; },
  finalizeAnswer(job) { rendered = job.answer; },
  renderRetrieval() {}, renderProcess() {}, updateRunStatusFromJob() {},
  async requestJson(url) {
    requests.push(url);
    return { status: "completed", answer: "恢复" };
  },
});
const code = fs.readFileSync("app/web_static/js/views/ask.js", "utf8");
vm.runInContext(code.slice(code.indexOf("class StaleAnswer"), code.indexOf("async function ask(")), context);

(async () => {
  let result = context.waitForAnswer("a", 1);
  assert.equal(source.url, "/api/answer-jobs/a/events");
  source.push({ status: "running", answer: "已" });
  source.push({ delta: "生成" });
  assert.equal(rendered, "已生成");
  source.push({ status: "completed", answer: "最终" });
  await result;
  assert.ok(source.closed);
  assert.equal(rendered, "最终");
  assert.deepEqual(requests, []);

  result = context.waitForAnswer("a", 1);
  source.onerror();
  await result;
  assert.equal(rendered, "恢复");
  assert.deepEqual(requests, ["/api/answer-jobs/a"]);

  result = context.waitForAnswer("a", 1);
  context.convState.epoch++;
  vm.runInContext("stopAnswerStream()", context);
  await assert.rejects(result, vm.runInContext("StaleAnswer", context));
  assert.ok(source.closed);
  console.log("PASS: answer events, fallback and conversation switch.");
})();
