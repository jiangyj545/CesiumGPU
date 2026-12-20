/**
 * diag.mjs — 逐帧归因工具（scripts/bench/diag.mjs）的纯函数库：帧级分位、尖峰切分、
 * 分段统计、CDP CPU Profile 聚合、markdown 渲染。无 I/O、无浏览器、无全局状态，可直接单测。
 *
 * 口径（与 scripts/bench/lib/stats.mjs 一致）：
 * - 坏样本（NaN / ±Infinity / 非 number）不参与统计；空输入返回 null / 空数组，不抛错；
 * - percentile 用 nearest-rank（ceil(p/100 × n)）；p95 / p99 走同一实现；
 * - 尖峰帧定义：所选指标 ≥ 该指标 p95 的帧（含等号）。样本全等时 p95 == 全部取值 → 所有帧
 *   都是尖峰、normal 组为空，此时 `comparable=false`（对比表无意义，如实标注）；
 * - 分段耗时允许嵌套（如 globe.update ⊃ terrainLayer.update、render ⊃ _encodeRenderPasses ⊃
 *   各 pass.execute），parent 段是 inclusive 口径，子段会与 parent 重叠；`shareOfRenderPct`
 *   分母是 render 合计，因此各段之和可能 > 100%。缺失的段在该帧按 0 计（未走到该路径 = 零耗时）；
 * - CPU Profile：Chrome `.cpuprofile` 的 `timeDeltas` 单位 µs；self = 采样归属该 node 的 delta 之和；
 *   inclusive = self 沿 parent 链向祖先累加（parent 由 `nodes[].children` 反推）。
 */
import { finiteValues, median, percentile, max as maxOf } from './stats.mjs';

const round3 = (v) => (typeof v === 'number' && Number.isFinite(v) ? Math.round(v * 1000) / 1000 : v);
const round2 = (v) => (typeof v === 'number' && Number.isFinite(v) ? Math.round(v * 100) / 100 : v);

/** 帧记录上可用的顶层指标名（`metrics` 表展示的四个）。 */
export const FRAME_METRICS = Object.freeze(['render', 'preRender', 'rafInterval', 'longTaskMs']);

/**
 * 取单帧某个指标的值。`metric` 形如 `'render'`（帧顶层字段）或 `'seg:globe.update'`（分段）。
 * 缺失 / 非法返回 undefined（调用方按需过滤）。
 */
export function frameValue(frame, metric) {
  if (!frame || typeof frame !== 'object') return undefined;
  if (typeof metric !== 'string' || !metric) return undefined;
  if (metric.startsWith('seg:')) {
    const name = metric.slice(4);
    if (!name || !frame.segments || typeof frame.segments !== 'object') return undefined;
    return frame.segments[name];
  }
  return frame[metric];
}

/** 分段值：缺失按 0（该帧未执行该段），非有限值也按 0。 */
function segValue(frame, name) {
  const v = frame && frame.segments && typeof frame.segments === 'object' ? frame.segments[name] : undefined;
  return typeof v === 'number' && Number.isFinite(v) ? v : 0;
}

/** 从帧序列提取指标序列（缺失位置为 undefined）。 */
export function frameSeries(frames, metric = 'render') {
  const list = Array.isArray(frames) ? frames : [];
  return list.map((f) => frameValue(f, metric));
}

/** 一组数值的六项分位：nearest-rank p50/p95/p99 + min/max/mean；无有效样本时全 null。 */
export function percentileSummary(values) {
  const finite = finiteValues(values);
  if (finite.length === 0) {
    return { samples: 0, minMs: null, p50Ms: null, p95Ms: null, p99Ms: null, maxMs: null, meanMs: null };
  }
  let sum = 0;
  for (const v of finite) sum += v;
  return {
    samples: finite.length,
    minMs: round3(Math.min(...finite)),
    p50Ms: round3(percentile(finite, 50)),
    p95Ms: round3(percentile(finite, 95)),
    p99Ms: round3(percentile(finite, 99)),
    maxMs: round3(maxOf(finite)),
    meanMs: round3(sum / finite.length),
  };
}

/** 帧级指标分位表：`{ [metric]: percentileSummary }`。 */
export function frameMetricSummary(frames, metrics = FRAME_METRICS) {
  const out = {};
  for (const m of metrics) out[m] = percentileSummary(frameSeries(frames, m));
  return out;
}

/**
 * 按指标 p95 切分尖峰帧。
 * @returns {{ metric: string, thresholdMs: number|null, spikeIndices: number[], normalIndices: number[],
 *   spikeCount: number, normalCount: number, comparable: boolean, ok: boolean }}
 */
export function splitSpikes(frames, { metric = 'render' } = {}) {
  const list = Array.isArray(frames) ? frames : [];
  const vals = frameSeries(list, metric);
  const finite = finiteValues(vals);
  const threshold = percentile(finite, 95);
  const base = {
    metric, thresholdMs: round3(threshold), spikeIndices: [], normalIndices: [],
    spikeCount: 0, normalCount: 0, comparable: false, ok: false,
  };
  if (threshold === null || finite.length === 0) return base;
  for (let i = 0; i < vals.length; i++) {
    const v = vals[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) continue; // 坏样本不进任何组
    if (v >= threshold) base.spikeIndices.push(i);
    else base.normalIndices.push(i);
  }
  base.spikeCount = base.spikeIndices.length;
  base.normalCount = base.normalIndices.length;
  base.comparable = base.spikeCount > 0 && base.normalCount > 0;
  base.ok = true;
  return base;
}

/** 帧序列里出现过的所有分段名（字典序）。 */
export function segmentNames(frames) {
  const names = new Set();
  for (const f of (Array.isArray(frames) ? frames : [])) {
    if (!f || !f.segments || typeof f.segments !== 'object') continue;
    for (const k of Object.keys(f.segments)) names.add(k);
  }
  return [...names].sort();
}

/**
 * 分段统计表：每段在全部帧上（缺失按 0）的中位 / p95 / max / 合计 / 占 render 合计百分比。
 * @returns {Array<{ name: string, presentIn: number, medianMs: number, p95Ms: number, maxMs: number,
 *   totalMs: number, shareOfRenderPct: number|null }>}
 */
export function segmentTable(frames) {
  const list = Array.isArray(frames) ? frames : [];
  const names = segmentNames(list);
  let renderTotal = 0;
  for (const f of list) {
    const v = frameValue(f, 'render');
    if (typeof v === 'number' && Number.isFinite(v)) renderTotal += v;
  }
  const rows = [];
  for (const name of names) {
    const vals = [];
    let presentIn = 0;
    for (const f of list) {
      const raw = f && f.segments && typeof f.segments === 'object' ? f.segments[name] : undefined;
      if (typeof raw === 'number' && Number.isFinite(raw)) presentIn++;
      vals.push(segValue(f, name));
    }
    let total = 0;
    for (const v of vals) total += v;
    rows.push({
      name,
      presentIn,
      medianMs: round3(median(vals) ?? 0),
      p95Ms: round3(percentile(vals, 95) ?? 0),
      maxMs: round3(maxOf(vals) ?? 0),
      totalMs: round3(total),
      shareOfRenderPct: renderTotal > 0 ? round2((total / renderTotal) * 100) : null,
    });
  }
  rows.sort((a, b) => b.medianMs - a.medianMs || a.name.localeCompare(b.name));
  return rows;
}

/**
 * 尖峰对比表：spike 帧 vs normal 帧各段（含帧级指标）的耗时中位对比，按 Δ 降序。
 * 段缺失按 0；帧级指标缺失（非有限）不参与中位。
 */
export function spikeBreakdown(frames, { metric = 'render' } = {}) {
  const list = Array.isArray(frames) ? frames : [];
  const split = splitSpikes(list, { metric });
  const names = [];
  for (const m of ['render', 'preRender', 'rafInterval']) names.push({ name: m, isFrameMetric: true });
  const frameNames = new Set(names.map((n) => n.name));
  for (const name of segmentNames(list)) {
    // 分段名与帧级指标同名（'render' / 'preRender' 同时是段名）→ 帧级行已覆盖，跳过避免表格重复两行
    if (frameNames.has(name)) continue;
    names.push({ name, isFrameMetric: false });
  }

  const spikeFrames = split.spikeIndices.map((i) => list[i]);
  const normalFrames = split.normalIndices.map((i) => list[i]);
  const rows = [];
  for (const { name, isFrameMetric } of names) {
    const pick = (f) => (isFrameMetric ? frameValue(f, name) : segValue(f, name));
    const sMed = median(spikeFrames.map(pick));
    const nMed = median(normalFrames.map(pick));
    if (sMed === null && nMed === null) continue;
    const delta = sMed !== null && nMed !== null ? sMed - nMed : null;
    const ratio = sMed !== null && nMed !== null && nMed > 0 ? round2(sMed / nMed) : null;
    const deltaPct = sMed !== null && nMed !== null && nMed > 0 ? round2((delta / nMed) * 100) : null;
    rows.push({
      name, isFrameMetric,
      spikeMedianMs: round3(sMed), normalMedianMs: round3(nMed),
      deltaMs: round3(delta), deltaPct, ratio,
    });
  }
  rows.sort((a, b) => (b.deltaMs ?? -Infinity) - (a.deltaMs ?? -Infinity) || a.name.localeCompare(b.name));
  return {
    metric: split.metric, thresholdMs: split.thresholdMs, ok: split.ok, comparable: split.comparable,
    spikeCount: split.spikeCount, normalCount: split.normalCount, rows,
  };
}

/** 把 `installed` 元信息（path / calls）并进分段统计行；未安装的段保留 path=null。 */
export function mergeSegmentMeta(rows, installed) {
  const meta = new Map();
  for (const it of (Array.isArray(installed) ? installed : [])) {
    if (it && typeof it.name === 'string') meta.set(it.name, it);
  }
  return (Array.isArray(rows) ? rows : []).map((r) => {
    const m = meta.get(r.name);
    return { ...r, path: m && typeof m.path === 'string' ? m.path : null, calls: m && Number.isFinite(m.calls) ? m.calls : null };
  });
}

// ── CPU Profile（Chrome .cpuprofile）────────────────────────────────────────

/**
 * 把 profile 里的脚本 URL 转成仓库相对路径：
 * - vite `/@fs/<repoRoot>/src/x.ts` → `src/x.ts`（Windows 盘符不区分大小写；POSIX 绝对路径前导 `/` 也认）；
 * - vite 直接托管的 `/src/...`、`/node_modules/...`、`/scripts/...`、`/tests/...`、`/public/...` → 去掉前导 `/`；
 * - 去掉 `?t=...` / `?v=...` 查询串；空串 / 非 http 协议原样返回（`chrome-extension://` 等）。
 */
export function normalizeProfileUrl(url, { repoRoot = '' } = {}) {
  let s = typeof url === 'string' ? url.trim() : '';
  if (!s) return '';
  s = s.split('#')[0].split('?')[0];
  const http = /^https?:\/\/[^/]+(\/.*)$/.exec(s);
  if (http) s = http[1];
  if (s.startsWith('/@fs/')) {
    let fs = s.slice('/@fs/'.length);
    try { fs = decodeURIComponent(fs); } catch { /* 非法转义：保留原串 */ }
    const root = String(repoRoot || '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
    const fsNorm = fs.replace(/^\/+/, '');
    if (root && fsNorm.toLowerCase().startsWith(root.toLowerCase() + '/')) return fsNorm.slice(root.length + 1);
    return fsNorm;
  }
  if (/^\/(src|scripts|tests|node_modules|public)\//.test(s)) return s.slice(1);
  if (s.startsWith('file://')) return s.slice('file://'.length).replace(/^\/([A-Za-z]:)/, '$1');
  return s;
}

const SPECIAL_NAMES = new Set(['(garbage collector)', '(program)', '(idle)', '(root)', '(native)', '(compiler)']);
const EMPTY_PROFILE = () => ({
  ok: false, error: null, durationMs: null, sampleCount: 0, totalMs: 0, truncatedSamples: 0,
  selfTop: [], inclusiveTop: [], special: [],
  renderChain: { found: false, totalMs: null, roots: [], inclusiveTop: [], selfTop: [] },
});

const msOf = (us) => Math.round(us) / 1000; // µs → ms，保留 3 位小数
const pctOf = (us, totalUs) => (totalUs > 0 ? Math.round((us / totalUs) * 10000) / 100 : null);

/** Scene.render 调用链根节点判定（页面把 scene.render 包了一层，V8 对 bind 后的函数可能报 `bound render`）。 */
function isRenderRootNode(node, repoRoot) {
  if (!node || typeof node !== 'object') return false;
  const cf = node.callFrame && typeof node.callFrame === 'object' ? node.callFrame : {};
  const fn = typeof cf.functionName === 'string' ? cf.functionName : '';
  const url = normalizeProfileUrl(cf.url, { repoRoot });
  const fnOk = fn === 'render' || fn === 'bound render' || /(^|\s)render$/.test(fn);
  const urlOk = /(^|\/)src\/scene\/Scene\.ts$/.test(url);
  return fnOk && urlOk;
}

/**
 * 聚合 Chrome CPU Profile（`Profiler.stop` 的 `profile`）：
 * ① self-time top N（functionName + 仓库相对 url:line）；② 以 Scene.render 调用链为根的 inclusive top N
 * （node tree children 反推 parent，self 沿父链累加）；③ GC / (program) / (idle) 等伪帧占比。
 * 缺字段 / 非法输入返回 `ok:false` + `error`（不抛）；samples 与 timeDeltas 长度不一致时按短的处理并记
 * `truncatedSamples`。
 */
export function aggregateProfile(profile, { repoRoot = '', topN = 40 } = {}) {
  if (!profile || typeof profile !== 'object') return { ...EMPTY_PROFILE(), error: 'profile 不是对象' };
  const nodes = Array.isArray(profile.nodes) ? profile.nodes : null;
  const samples = Array.isArray(profile.samples) ? profile.samples : null;
  const timeDeltas = Array.isArray(profile.timeDeltas) ? profile.timeDeltas : null;
  if (!nodes || !samples || !timeDeltas) {
    return { ...EMPTY_PROFILE(), error: 'profile 缺少 nodes / samples / timeDeltas 数组' };
  }
  const limit = Number.isInteger(topN) && topN > 0 ? topN : 40;
  const byId = new Map();
  for (const n of nodes) if (n && typeof n === 'object' && n.id !== undefined && n.id !== null) byId.set(n.id, n);
  // children → parent（child 已有 parent 时保留首个，防止重复 children 造成环）
  const parent = new Map();
  for (const n of byId.values()) {
    if (!Array.isArray(n.children)) continue;
    for (const c of n.children) if (!parent.has(c)) parent.set(c, n.id);
  }
  // self：每个样本的 timeDelta 归属 samples[i] 指向的 node
  const selfUs = new Map();
  let totalUs = 0;
  let sampleCount = 0;
  const count = Math.min(samples.length, timeDeltas.length);
  for (let i = 0; i < count; i++) {
    const d = timeDeltas[i];
    const id = samples[i];
    if (typeof d !== 'number' || !Number.isFinite(d) || d < 0) continue;
    if (!byId.has(id)) continue; // 样本指向不存在的 node：丢弃（缺字段容错）
    selfUs.set(id, (selfUs.get(id) || 0) + d);
    totalUs += d;
    sampleCount++;
  }
  // inclusive：self 沿父链向祖先累加（跳数上限防环）
  const inclUs = new Map();
  for (const [id, us] of selfUs) {
    let cur = id;
    for (let hops = 0; cur !== undefined && hops < 4096; hops++) {
      inclUs.set(cur, (inclUs.get(cur) || 0) + us);
      cur = parent.get(cur);
    }
  }
  // 按 functionName|url:line 聚合（递归 / 多调用点同函数相加，inclusive 可能重复计数，报告中注明）
  const agg = new Map();
  const special = new Map();
  for (const [id, node] of byId) {
    const self = selfUs.get(id) || 0;
    const incl = inclUs.get(id) || 0;
    if (self === 0 && incl === 0) continue;
    const cf = node.callFrame && typeof node.callFrame === 'object' ? node.callFrame : {};
    const functionName = typeof cf.functionName === 'string' && cf.functionName ? cf.functionName : '(anonymous)';
    const url = normalizeProfileUrl(cf.url, { repoRoot });
    if (SPECIAL_NAMES.has(functionName) && url === '') {
      special.set(functionName, (special.get(functionName) || 0) + self);
      continue;
    }
    const line = Number.isInteger(cf.lineNumber) && cf.lineNumber >= 0 ? cf.lineNumber + 1 : 0;
    const column = Number.isInteger(cf.columnNumber) && cf.columnNumber >= 0 ? cf.columnNumber + 1 : 0;
    const key = `${functionName}|${url}:${line}`;
    const e = agg.get(key) || { key, functionName, url, line, column, selfUs: 0, inclUs: 0, nodes: 0, ids: [] };
    e.selfUs += self; e.inclUs += incl; e.nodes += 1; e.ids.push(id);
    agg.set(key, e);
  }
  const toEntry = (e, denomUs, denomField) => ({
    key: e.key, functionName: e.functionName, url: e.url, line: e.line, column: e.column, nodes: e.nodes,
    selfMs: msOf(e.selfUs), inclusiveMs: msOf(e.inclUs),
    selfPct: pctOf(e.selfUs, totalUs), inclusivePct: pctOf(e.inclUs, totalUs),
    ...(denomField ? { [denomField]: pctOf(e.inclUs, denomUs) } : {}),
  });
  const all = [...agg.values()];
  const selfTop = all.slice().sort((a, b) => b.selfUs - a.selfUs || a.key.localeCompare(b.key)).slice(0, limit).map((e) => toEntry(e));
  const inclusiveTop = all.slice().sort((a, b) => b.inclUs - a.inclUs || a.key.localeCompare(b.key)).slice(0, limit).map((e) => toEntry(e));
  const specialList = [...special.entries()]
    .map(([name, us]) => ({ name, ms: msOf(us), pct: pctOf(us, totalUs) }))
    .sort((a, b) => b.ms - a.ms || a.name.localeCompare(b.name));

  // Scene.render 子树：根 = Scene.ts 的 render 节点（含 `bound render`）；用 children 反推的 childMap 做 BFS
  const childMap = new Map();
  for (const [child, par] of parent) {
    if (!childMap.has(par)) childMap.set(par, []);
    childMap.get(par).push(child);
  }
  const rootIds = [...byId.values()].filter((n) => isRenderRootNode(n, repoRoot)).map((n) => n.id);
  let renderChain = { found: false, totalMs: null, roots: [], inclusiveTop: [], selfTop: [] };
  if (rootIds.length > 0) {
    const subtree = new Set(rootIds);
    const queue = rootIds.slice();
    while (queue.length > 0) {
      const id = queue.pop();
      for (const c of (childMap.get(id) || [])) {
        if (!subtree.has(c)) { subtree.add(c); queue.push(c); }
      }
    }
    let rootInclUs = 0;
    const roots = rootIds.map((id) => {
      const node = byId.get(id);
      const cf = node && node.callFrame && typeof node.callFrame === 'object' ? node.callFrame : {};
      const us = inclUs.get(id) || 0;
      rootInclUs += us;
      const url = normalizeProfileUrl(cf.url, { repoRoot });
      const line = Number.isInteger(cf.lineNumber) && cf.lineNumber >= 0 ? cf.lineNumber + 1 : 0;
      const fn = typeof cf.functionName === 'string' && cf.functionName ? cf.functionName : '(anonymous)';
      return { key: `${fn}|${url}:${line}`, functionName: fn, url, line, selfMs: msOf(selfUs.get(id) || 0), inclusiveMs: msOf(us) };
    });
    // 子树内按 key 重新聚合（同一函数可能有多处调用点 / 递归）
    const sub = new Map();
    for (const e of agg.values()) {
      let self = 0, incl = 0, hit = 0;
      for (const id of e.ids) {
        if (!subtree.has(id)) continue;
        self += selfUs.get(id) || 0;
        incl += inclUs.get(id) || 0;
        hit++;
      }
      if (hit === 0) continue;
      const c = sub.get(e.key) || { ...e, selfUs: 0, inclUs: 0, nodes: 0 };
      c.selfUs += self; c.inclUs += incl; c.nodes += hit;
      sub.set(e.key, c);
    }
    const subList = [...sub.values()];
    renderChain = {
      found: true,
      totalMs: msOf(rootInclUs),
      roots,
      inclusiveTop: subList.slice().sort((a, b) => b.inclUs - a.inclUs || a.key.localeCompare(b.key)).slice(0, limit)
        .map((e) => toEntry(e, rootInclUs, 'pctOfRender')),
      selfTop: subList.slice().sort((a, b) => b.selfUs - a.selfUs || a.key.localeCompare(b.key)).slice(0, limit)
        .map((e) => toEntry(e)),
    };
  }
  const durationMs = Number.isFinite(profile.startTime) && Number.isFinite(profile.endTime) && profile.endTime >= profile.startTime
    ? msOf(profile.endTime - profile.startTime) : null;
  const gc = special.get('(garbage collector)') || 0;
  return {
    ok: true,
    error: null,
    durationMs,
    sampleCount,
    totalMs: msOf(totalUs),
    truncatedSamples: samples.length - count,
    gcMs: msOf(gc),
    gcPct: pctOf(gc, totalUs),
    selfTop,
    inclusiveTop,
    special: specialList,
    renderChain,
  };
}

// ── markdown 渲染 ───────────────────────────────────────────────────────────

const num = (v, w = 3) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(w) : 'n/a');
const esc = (s) => String(s ?? '').replace(/\|/g, '\\|').replace(/\r?\n/g, ' ');

function mdTable(headers, rows) {
  const lines = [`| ${headers.map(esc).join(' | ')} |`, `| ${headers.map(() => '---').join(' | ')} |`];
  for (const r of rows) lines.push(`| ${r.map((c) => esc(c)).join(' | ')} |`);
  return lines.join('\n');
}

function renderMetricTable(metrics) {
  const rows = Object.entries(metrics || {}).map(([name, m]) => [
    name, m.samples ?? 0, num(m.minMs), num(m.p50Ms), num(m.p95Ms), num(m.p99Ms), num(m.maxMs), num(m.meanMs),
  ]);
  return mdTable(['指标 (ms)', '样本', 'min', 'p50', 'p95', 'p99', 'max', 'mean'], rows);
}

function renderSegmentTable(rows, { top = 60 } = {}) {
  const list = (rows || []).slice(0, top);
  return mdTable(
    ['段', '路径', '调用', '出现帧', '中位 ms', 'p95 ms', 'max ms', '合计 ms', '占 render%'],
    list.map((r) => [r.name, r.path ?? '', r.calls ?? '', r.presentIn, num(r.medianMs), num(r.p95Ms), num(r.maxMs), num(r.totalMs), num(r.shareOfRenderPct, 1)]),
  );
}

function renderSpikeBlock(sp) {
  if (!sp) return '_（无数据）_';
  const head = sp.ok
    ? `阈值：**${sp.metric} ≥ p95 = ${num(sp.thresholdMs)} ms** → spike ${sp.spikeCount} 帧 / normal ${sp.normalCount} 帧`
    : `指标 \`${sp.metric}\` 无有效样本，无法切分`;
  const note = sp.comparable ? '' : '\n\n> comparable=false：spike 或 normal 组为空（样本全等 / 帧数太少），对比表无意义。';
  const rows = (sp.rows || []).filter((r) => r.deltaMs !== null || r.spikeMedianMs !== null).slice(0, 40)
    .map((r) => [r.isFrameMetric ? `**${r.name}**` : r.name, num(r.spikeMedianMs), num(r.normalMedianMs), num(r.deltaMs), num(r.deltaPct, 1), num(r.ratio, 2)]);
  return [head, note.trim(), '', mdTable(['段 / 指标', 'spike 中位 ms', 'normal 中位 ms', 'Δ ms', 'Δ%', '倍数'], rows)].join('\n');
}

function renderProfileBlock(profile, profileError) {
  if (profileError) return `_CPU Profile 聚合失败：${profileError}_`;
  if (!profile) return '_（未开启 --profile）_';
  if (!profile.ok) return `_CPU Profile 聚合失败：${profile.error ?? 'unknown'}_`;
  const sp = (profile.special || []).map((s) => `${s.name} ${num(s.ms)} ms（${num(s.pct, 1)}%）`).join('；') || '无';
  const rc = profile.renderChain || { found: false };
  const lines = [
    `- 时长 ${num(profile.durationMs)} ms，样本 ${profile.sampleCount}，合计 ${num(profile.totalMs)} ms；GC ${num(profile.gcMs)} ms（${num(profile.gcPct, 1)}%）`,
    `- 伪帧占比：${sp}${profile.truncatedSamples > 0 ? `；samples/timeDeltas 长度不一致，截掉 ${profile.truncatedSamples} 个样本` : ''}`,
    `- Scene.render 调用链：${rc.found ? `找到 ${rc.roots.length} 个根（${(rc.roots || []).map((r) => `${r.functionName}@${r.url}:${r.line} incl ${num(r.inclusiveMs)} ms`).join('；')}），子树 inclusive 合计 ${num(rc.totalMs)} ms` : '**未找到**（按 \`functionName=render|bound render\` + \`src/scene/Scene.ts\` 判定；下面只给整幅 profile 的 inclusive 参考）'}`,
    '- 读法：inclusive 沿父链向祖先累加，递归 / 多调用点的同名函数会**重复计入**（多根时「子树合计」为各根之和）；只看相对大小，不当独占成本。',
    '',
    '### self-time top（函数 + 仓库相对 url:line）',
    '',
    mdTable(['#', '函数', '位置', 'self ms', 'self %'], (profile.selfTop || []).map((e, i) => [i + 1, e.functionName, `${e.url}:${e.line}`, num(e.selfMs), num(e.selfPct, 2)])),
    '',
  ];
  if (rc.found) {
    lines.push('### inclusive top（Scene.render 子树内）', '',
      mdTable(['#', '函数', '位置', 'incl ms', '占 Scene.render %', 'self ms'],
        (rc.inclusiveTop || []).map((e, i) => [i + 1, e.functionName, `${e.url}:${e.line}`, num(e.inclusiveMs), num(e.pctOfRender, 1), num(e.selfMs)])), '');
  } else {
    lines.push('### inclusive top（整幅 profile，参考）', '',
      mdTable(['#', '函数', '位置', 'incl ms', 'incl %', 'self ms'],
        (profile.inclusiveTop || []).map((e, i) => [i + 1, e.functionName, `${e.url}:${e.line}`, num(e.inclusiveMs), num(e.inclusivePct, 2), num(e.selfMs)])), '');
  }
  return lines.join('\n');
}

/**
 * 单场景 summary.md。`report` 结构见 scripts/bench/diag.mjs 的 sceneResult。
 */
export function renderSceneSummary(report) {
  const r = report || {};
  const cfg = r.config || {};
  const cap = r.capture || {};
  const installed = Array.isArray(r.installed) ? r.installed : [];
  const missed = Array.isArray(r.missed) ? r.missed : [];
  const uncalled = installed.filter((s) => s.calls === 0).map((s) => s.name);
  const segRows = (r.segments && Array.isArray(r.segments.rows)) ? r.segments.rows : [];
  const lines = [
    `# 逐帧归因：${r.scene}${r.repeatIndex > 0 ? `（repeat #${r.repeatIndex + 1}）` : ''}`,
    '',
    `- 状态：${r.ok ? 'OK' : `FAIL — ${r.error ?? 'unknown'}`}`,
    `- 采样：warmup ${cfg.warmup} 帧 → 记录 ${r.frameStats ? r.frameStats.frames : 0} 帧（目标 ${cfg.frames}）；longtask ${r.frameStats && r.frameStats.longTaskSupported ? '支持' : '不支持（无 PerformanceObserver longtask）'}`,
    `- 页面：\`${cfg.pagePath ?? ''}\``,
    `- 捕获：viewer ${cap.viewer ? '✓' : '✗'} / scene ${cap.scene ? '✓' : '✗'} / tileset ${cap.tileset ? '✓' : '✗'}；帧边界 = ${cap.boundary ?? 'n/a'}；引擎模块 \`${cap.engineUrl ?? ''}\``,
    ...(r.frameStats && r.frameStats.gating ? [
      `- GPU 背压门控：${r.frameStats.gating.enabled ? '生效' : '未生效'}；被门控跳过 ${r.frameStats.gating.gatedFrames ?? 'n/a'} 个 rAF（其中保持帧重放 ${r.frameStats.gating.heldFrames ?? 'n/a'} 个）——帧级分位按每个 rAF 记，被门控的 rAF render=0 会拉低 render 的 p50/p95；看真渲染帧耗时请结合分段表与 bench 的 cpuMs`,
    ] : []),
    `- 已挂段 ${installed.length} 个；未命中 ${missed.length} 个；已挂但窗口内 0 调用 ${uncalled.length} 个`,
    `- 用时 ${num(r.durationMs, 0)} ms；文件：${Object.values(r.files || {}).filter(Boolean).map((f) => `\`${f}\``).join('、') || 'n/a'}`,
    '',
  ];
  if (missed.length > 0) {
    lines.push('## 未命中段（路径不可达 / 功能未开启）', '', mdTable(['段', '路径'], missed.map((m) => [m.name, m.path ?? ''])), '');
  }
  if (uncalled.length > 0) {
    lines.push('## 已挂但窗口内 0 调用（功能关闭时属预期，如 TAA / postProcess / 阴影）', '', `- ${uncalled.join('、')}`, '');
  }
  if (r.frameStats) {
    lines.push('## 帧级分位（ms）', '', renderMetricTable(r.frameStats.metrics), '');
    lines.push('## 分段耗时（按中位降序；parent 段为 inclusive 口径，含子段）', '', renderSegmentTable(segRows), '');
  }
  if (r.spikes) {
    lines.push('## 尖峰分析（render = Scene.render 同步耗时，与 bench cpuMs 同口径）', '', renderSpikeBlock(r.spikes.render), '');
    lines.push('## 尖峰分析（rafInterval = rAF 间隔）', '', renderSpikeBlock(r.spikes.rafInterval), '');
  }
  lines.push('## CPU Profile（CDP Profiler，100 µs 采样）', '', renderProfileBlock(r.profile, r.profileError), '');
  const errors = Array.isArray(r.errors) ? r.errors : [];
  if (errors.length > 0) lines.push('## 错误 / 告警', '', ...errors.map((e) => `- [${e.kind}] ${e.message}`), '');
  if (r.cleanup) lines.push('## 清理', '', '```json', JSON.stringify(r.cleanup, null, 2), '```', '');
  return lines.join('\n');
}

/** 总 summary.md：`run = { runId, startedAt, args, scenes: [sceneResult], ok }`。 */
export function renderRunSummary(run) {
  const r = run || {};
  const scenes = Array.isArray(r.scenes) ? r.scenes : [];
  const rows = scenes.map((s) => {
    const m = s.frameStats && s.frameStats.metrics ? s.frameStats.metrics : {};
    const f = (k) => (m[k] ? `${num(m[k].p50Ms)} / ${num(m[k].p95Ms)} / ${num(m[k].maxMs)}` : 'n/a');
    return [s.scene, s.repeatIndex + 1, s.ok ? 'OK' : `FAIL: ${s.error ?? ''}`, f('render'), f('rafInterval'), f('longTaskMs'),
      (s.missed || []).length, s.profile ? '是' : '否', `${s.dirName}/summary.md`];
  });
  const lines = [
    '# 性能归因诊断（scripts/bench/diag.mjs）',
    '',
    `- runId：${r.runId ?? ''}；开始：${r.startedAt ?? ''}；参数：\`${JSON.stringify(r.args ?? {})}\``,
    `- 总状态：${r.ok ? 'OK' : 'FAIL（有场景失败 / 清理不净 / 页面报错，见各场景 summary）'}`,
    '',
    mdTable(['场景', 'repeat', '状态', 'render p50/p95/max ms', 'raf p50/p95/max ms', 'longTask ms p50/p95/max', '未命中段', 'profile', '详情'], rows),
    '',
  ];
  const errs = scenes.flatMap((s) => (s.errors || []).map((e) => `${s.scene}: [${e.kind}] ${e.message}`));
  if (errs.length > 0) lines.push('## 全部错误 / 告警', '', ...errs.map((e) => `- ${e}`), '');
  return lines.join('\n');
}
