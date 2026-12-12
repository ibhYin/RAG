// Run: node tests/test_self_query_stage.cjs. 条件提取阶段的真实渲染文字，不依赖浏览器或接口。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('app/web_static/js/views/ask.js', 'utf8');
const context = vm.createContext({});
// 只加载纯函数区段：阶段符号与阶段说明，不含页面初始化。
const start = source.indexOf('function stageSymbol(');
const end = source.indexOf('function setRunStatusLoading(');
assert.ok(start > 0 && end > start, '找不到阶段展示函数');
vm.runInContext(source.slice(start, end), context);

function text(key, stage) {
  context.key = key;
  context.stage = stage;
  return vm.runInContext('stageDetail(key, stage)', context);
}

assert.equal(text('self_query', {status: 'completed', detail: {company: '金达威', duration_ms: 120}}),
  '识别到「金达威」 · 仅检索该公司文档 · 120 ms');
assert.equal(text('self_query', {status: 'completed', detail: {company: '金达威', fallback: 'unfiltered'}}),
  '识别到「金达威」 · 筛选无结果，已改为全部文档');
assert.equal(text('self_query', {status: 'skipped', detail: {reason: 'no_company'}}), '已跳过 · 问题未针对具体公司');
assert.equal(text('self_query', {status: 'skipped', detail: {reason: 'no_companies'}}), '已跳过 · 知识库未标记公司');
assert.match(text('self_query', {status: 'degraded', detail: {error_message: 'Timeout'}}), /提取失败，未按公司筛选 · Timeout/);
assert.equal(text('self_query', {status: 'pending', detail: {}}), '等待执行');

// 进度栏紧跟在「意图识别与改写」之后列出该阶段，顺序即渲染顺序。
const listStart = source.indexOf('const processDefinitions = [');
const list = source.slice(listStart, source.indexOf('];', listStart));
assert.match(list, /\["condense", "意图识别与改写"\],\s*\["self_query", "条件提取"\]/);
console.log('self-query stage checks passed');

// 识别公司进行中时，状态行有对应的提示。
const statusStart = source.indexOf('function updateRunStatusFromJob(');
const statusEnd = source.indexOf('// --- asking', statusStart);
assert.ok(statusStart > 0 && statusEnd > statusStart, '找不到状态行函数');
context.job = {status: 'running', retrieval_method: 'hybrid', stages: {
  condense: {status: 'skipped'}, self_query: {status: 'running'}, encode: {status: 'pending'},
  vector_search: {status: 'pending'}, rerank: {status: 'pending'}, answer: {status: 'pending'},
}};
context.shown = [];
context.el = {runStatus: {replaceChildren() {}, append() {}, set textContent(value) { context.shown.push(value); }}};
vm.runInContext(source.slice(statusStart, statusEnd), context);
context.setRunStatusLoading = (loading, message) => context.shown.push(message);
vm.runInContext('updateRunStatusFromJob(job)', context);
assert.deepEqual(context.shown, ['正在识别问题针对的公司...']);
console.log('self-query run-status check passed');
