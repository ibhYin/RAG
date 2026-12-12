// Run: node tests/test_compress_stage_ui.cjs. 上下文压缩阶段的真实渲染文字，不依赖浏览器或接口。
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

assert.equal(text('compress', {status: 'pending', detail: {}}), '等待执行');
assert.equal(
  text('compress', {status: 'running', detail: {target_rate: 0.6, chunks: 6}}),
  '正在压缩 · 保留比例 0.6 · 输入 6 块');
assert.equal(
  text('compress', {status: 'completed', detail: {model: 'llmlingua-2-bert-base-multilingual-cased-meetingbank', chunks: 6, input_tokens: 3021, kept_tokens: 1876, target_rate: 0.6, unchanged_chunks: 1, duration_ms: 812}}),
  'llmlingua-2-bert-base-multilingual-cased-meetingbank · 6 块 · 3021 → 1876 tokens · 保留比例 0.6 · 1 块未压缩 · 812 ms');
assert.equal(
  text('compress', {status: 'skipped', detail: {reason: 'disabled'}}),
  '已跳过 · 功能关闭');
assert.equal(
  text('compress', {status: 'skipped', detail: {reason: 'no_hits'}}),
  '已跳过 · 没有召回');
assert.match(
  text('compress', {status: 'degraded', detail: {error_message: 'RuntimeError', duration_ms: 90}}),
  /失败回退 · RuntimeError · 90 ms/);

// 进度栏在「模型重排」和「生成答案」之间列出该阶段，顺序即渲染顺序。
const listStart = source.indexOf('const processDefinitions = [');
const list = source.slice(listStart, source.indexOf('];', listStart));
assert.match(list, /\["rerank", "模型重排"\],\s*\["compress", "上下文压缩"\],\s*\["answer", "生成答案"\]/);
console.log('compress stage UI checks passed');
