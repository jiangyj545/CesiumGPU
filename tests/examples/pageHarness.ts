/**
 * pageHarness.ts —— 示例页内联 <script type="module"> 的「抽出源码执行」底座（纯 CPU：不碰 WebGPU / 真浏览器 / 网络）。
 * 不是 spec（文件名不带 .spec，vitest 不收集），供 trainingCockpitPage.spec.ts / examinerDebriefPage.spec.ts 共用。
 *
 * 为什么要它：文本契约测试会把错误写法钉成契约（平台仓 M4 批次前的教训），而两个 M4 页面的会话节拍 / 出错恢复 /
 * 关会话 / 渲染转义都写在页面内联脚本里，没法直接 import。这里把内联脚本原样抽出来，剥掉 import 语句后用 new Function
 * 执行：引擎与 DemoUtils 给最小桩（148 页在没有 WebGPU 时本来就走「无画面、纯会话」分支），DOM / window / 定时器给假件，
 * 于是「点交还时 20 Hz 节拍会不会撞 409」「done 后有没有真的 close」「恶意 episode 会不会被直插 innerHTML」都能实跑。
 */
// @ts-ignore -- 本仓 devDependencies 不含 @types/node（tsconfig 的 types 只有 @webgpu/types）
import { readFileSync } from 'node:fs';
// @ts-ignore -- 同上
import { join } from 'node:path';
// @ts-ignore -- 示例页逻辑层是纯 JS ESM（不在 tsconfig include 内）
import * as cockpit from '../../public/examples/js/cockpit-session.js';
// @ts-ignore -- 同上
import * as examiner from '../../public/examples/js/examiner-debrief.js';

declare const __dirname: string;

export const ROOT = join(__dirname, '../..');
export const COCKPIT_PAGE = '148_trainingCockpit.html';
export const EXAMINER_PAGE = '149_examinerDebrief.html';

export function readText(rel: string): string {
  return readFileSync(join(ROOT, rel), 'utf8');
}

/** 页面内联 <script type="module"> 的正文（原样，不转义） */
export function moduleScript(rel: string): string {
  const html = readText(rel);
  const m = /<script\b[^>]*\btype\s*=\s*["']module["'][^>]*>([\s\S]*?)<\/script>/.exec(html);
  if (!m) throw new Error(`${rel} 没有 <script type="module">`);
  return m[1];
}

/** 剥掉行首的 import 语句（多行 import 也认），其余原样 */
export function stripImports(code: string): string {
  return code.replace(/^[ \t]*import\s+[\s\S]*?from\s+['"][^'"]+['"];?/gm, '');
}

// ───────────────────────────── 模板字符串插值扫描 ─────────────────────────────
function skipQuoted(s: string, i: number, q: string): number {
  i += 1;
  while (i < s.length && s[i] !== q) { if (s[i] === '\\') i += 1; i += 1; }
  return i + 1;
}
function isRegexStart(s: string, i: number): boolean {
  let j = i - 1;
  while (j >= 0 && /\s/.test(s[j])) j -= 1;
  if (j < 0) return true;
  if ('(,=:[!&|?{};+-*%~^<>'.includes(s[j])) return true;
  return /\b(return|typeof|case|in|of|do|else)\s*$/.test(s.slice(Math.max(0, j - 7), j + 1));
}
function skipRegex(s: string, i: number): number {
  i += 1;
  let inClass = false;
  while (i < s.length) {
    if (s[i] === '\\') { i += 2; continue; }
    if (s[i] === '[') inClass = true;
    else if (s[i] === ']') inClass = false;
    else if (s[i] === '/' && !inClass) break;
    i += 1;
  }
  return i + 1;
}
/** 读一个模板字符串（s[i] === '`'），把其中每个 ${…} 的顶层表达式推入 out（嵌套模板的插值一并收集）；返回其后一位 */
function readTemplate(s: string, i: number, out: string[]): number {
  i += 1;
  while (i < s.length && s[i] !== '`') {
    if (s[i] === '\\') { i += 2; continue; }
    if (s[i] === '$' && s[i + 1] === '{') {
      const start = i + 2;
      let depth = 1;
      let j = start;
      while (j < s.length && depth > 0) {
        const ch = s[j];
        if (ch === '`') { j = readTemplate(s, j, out); continue; }
        if (ch === "'" || ch === '"') { j = skipQuoted(s, j, ch); continue; }
        if (ch === '{') depth += 1;
        else if (ch === '}') depth -= 1;
        j += 1;
      }
      out.push(s.slice(start, j - 1).trim());
      i = j;
      continue;
    }
    i += 1;
  }
  return i + 1;
}
/** 扫一段 JS 源码里的全部模板字符串，返回各 ${…} 的顶层表达式（按出现顺序） */
export function templateExpressions(src: string): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    if (c === "'" || c === '"') { i = skipQuoted(src, i, c); continue; }
    if (c === '`') { i = readTemplate(src, i, out); continue; }
    if (c === '/' && src[i + 1] === '/') { const nl = src.indexOf('\n', i); if (nl < 0) break; i = nl; continue; }
    if (c === '/' && src[i + 1] === '*') { const e = src.indexOf('*/', i + 2); if (e < 0) break; i = e + 2; continue; }
    if (c === '/' && isRegexStart(src, i)) { i = skipRegex(src, i); continue; }
    i += 1;
  }
  return out;
}

/** 从 `.innerHTML` 赋值处起，按括号深度切到同一条语句的结尾（箭头函数体里的分号不算结尾） */
function innerHtmlStatements(src: string): string[] {
  const out: string[] = [];
  const re = /\.innerHTML\s*=[^=]/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(src)) !== null) {
    let i = m.index + m[0].length;
    let depth = 0;
    let j = i;
    for (; j < src.length; j++) {
      const ch = src[j];
      if (ch === "'" || ch === '"') { j = skipQuoted(src, j, ch) - 1; continue; }
      if (ch === '`') { const nested: string[] = []; j = readTemplate(src, j, nested) - 1; continue; }
      if (ch === '(' || ch === '[' || ch === '{') depth += 1;
      else if (ch === ')' || ch === ']' || ch === '}') depth -= 1;
      else if (ch === ';' && depth <= 0) break;
    }
    out.push(src.slice(i, j));
  }
  return out;
}

const SAFE_HEAD = /^(esc|num|fmtT|numOr)\(/;
const MEMBER = /[A-Za-z_$][\w$]*\s*\.\s*[A-Za-z_$][\w$]*/;
/**
 * HTML 插值静态守卫：`…innerHTML = …` 语句里每个模板插值，要么整体包在 esc() / num() / fmtT() / numOr() 里，
 * 要么表达式里不出现任何「对象.字段」读取（纯字面量 / 查表结果）。带字段读取却没包的，直插就是 XSS / 属性逃逸入口
 * （M4 审查发现的 149 页 m.points / final_points / gt.waypoint 直插）。
 */
export function rawHtmlInterpolations(script: string): string[] {
  const bad: string[] = [];
  for (const stmt of innerHtmlStatements(script)) {
    for (const expr of templateExpressions(stmt)) {
      if (SAFE_HEAD.test(expr)) continue;
      const noStrings = expr.replace(/'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"/g, "''");
      if (MEMBER.test(noStrings)) bad.push(expr.replace(/\s+/g, ' ').slice(0, 90));
    }
  }
  return bad;
}

// ───────────────────────────── 假 DOM / window ─────────────────────────────
export interface FakeDom {
  record: Record<string, string>;          // 各元素最近一次 innerHTML
  document: any;
  window: any;
  el: (id: string) => any;
  dispatch: (type: string, ev?: any) => void;
}
export function makeDom(): FakeDom {
  const record: Record<string, string> = {};
  const els = new Map<string, any>();
  const mk = (id: string) => {
    const el: any = {
      id, textContent: '', className: '', disabled: false, onclick: null, value: '', style: {}, dataset: {}, title: '',
      checked: false, type: '', tagName: '',
      offsetHeight: 80, innerText: '', files: null, _html: '',
      _listeners: new Map<string, Array<(ev?: any) => void>>(),
      classList: { toggle() {}, add() {}, remove() {} },
      querySelectorAll() { return []; },
      querySelector() { return null; },
      addEventListener(type: string, fn: (ev?: any) => void) { if (!el._listeners.has(type)) el._listeners.set(type, []); el._listeners.get(type)!.push(fn); },
      remove() {},
      click() { if (el.onclick) el.onclick(); },
      // 触发元素上的事件：on<type> 属性处理器 + addEventListener 注册的监听（滑杆 input / 复选框 change 等）；默认带 target = 自己
      fire(type: string, ev?: any) {
        const e = { target: el, preventDefault() {}, ...(ev || {}) };
        const h = el['on' + type];
        if (typeof h === 'function') h(e);
        for (const fn of el._listeners.get(type) || []) fn(e);
      },
    };
    Object.defineProperty(el, 'innerHTML', { get: () => el._html, set: (v: unknown) => { el._html = String(v); record[id] = el._html; } });
    return el;
  };
  const listeners = new Map<string, Array<(ev?: any) => void>>();
  const document = {
    activeElement: null,   // 页面只在滑杆上比它（避免拖动时把 value 写回去）；没有聚焦元素 = null
    getElementById(id: string) { if (!els.has(id)) els.set(id, mk(id)); return els.get(id); },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    body: { appendChild() {}, removeChild() {}, innerText: 'x'.repeat(600) },
    createElement() { return { href: '', download: '', click() {}, remove() {}, style: {} }; },
    addEventListener() {},
  };
  const window: any = {
    addEventListener(type: string, fn: (ev?: any) => void) { if (!listeners.has(type)) listeners.set(type, []); listeners.get(type)!.push(fn); },
    dispatch(type: string, ev?: any) { for (const fn of listeners.get(type) || []) fn(ev || {}); },
  };
  return { record, document, window, el: (id) => document.getElementById(id), dispatch: (type, ev) => window.dispatch(type, ev) };
}

// ───────────────────────────── 149 考官席页 ─────────────────────────────
export function loadExaminerPage(search = ''): FakeDom & { hook: any } {
  const code = stripImports(moduleScript(`public/examples/${EXAMINER_PAGE}`));
  const dom = makeDom();
  const noNet = async () => { throw new Error('harness：考官席页加载路径不得联网'); };
  const fn = new Function(...Object.keys(examiner as any), 'document', 'window', 'location', 'URLSearchParams', 'fetch', `${code}\n;return window.__M4_EXAMINER__;`);
  const hook = fn(...Object.values(examiner as any), dom.document, dom.window, { search }, URLSearchParams, noNet);
  return { ...dom, hook };
}

// ───────────────────────────── 148 操作席页 ─────────────────────────────
export interface CockpitPage extends FakeDom {
  hook: any;
  intervals: () => number;          // 当前「在跑」的步进节拍定时器数（周期 < 100 ms 的假 setInterval；20 Hz 步进 = 50 ms；100 ms 的手柄自检读数不算）
  intervalLog: string[];            // 步进节拍的起停记录（'start' / 'stop'；100 ms 自检定时器不记）
  timers: () => Array<{ fn: Function; ms: number; on: boolean }>;   // 全部假定时器（含手柄自检 10 Hz）
  runTimers: (ms: number) => number;                                // 手动跑一拍周期为 ms 的在跑定时器（测试里驱动 10 Hz 自检）
  historyLog: string[];             // history.replaceState 的 url 参数记录（地址栏随动）
}
/**
 * 载入 148 页内联脚本：引擎给最小桩、DemoUtils.startup 直接抛（无 WebGPU 分支——页面本来就走「无画面、纯会话」），
 * setInterval / clearInterval 给假件（节拍开关只记状态，测试用钩子 tick() 逐拍驱动）。
 * 会话请求走页面逻辑层的缺省 fetch（globalThis.fetch）——调用方负责临时替换。
 */
export function loadCockpitPage(opts: { search?: string; fetchImpl?: (...a: any[]) => Promise<any>; eventSourceImpl?: any; navigator?: any; pathname?: string } = {}): CockpitPage {
  const code = stripImports(moduleScript(`public/examples/${COCKPIT_PAGE}`));
  const dom = makeDom();
  // 假定时器：步进节拍（20 Hz → 50 ms，周期 < 100 ms）记进 intervals() / intervalLog；100 ms 的手柄自检读数是另一个定时器，单独记在 timers() 里
  const timers: Array<{ fn: Function; ms: number; on: boolean }> = [];
  const intervalLog: string[] = [];
  const historyLog: string[] = [];
  const values: Record<string, unknown> = {
    engine: { Cartesian3: { EARTH_RADIUS: 6378137 }, Camera: { EARTH_SCALE: 6378137 }, Cartographic: { fromCartesian: () => ({ longitude: 0, latitude: 0, height: 0 }) } },
    ...(cockpit as any),
    DemoUtils: { startup: async () => { throw new Error('harness：无 WebGPU'); }, showError() {} },
    document: dom.document, window: dom.window,
    location: { search: opts.search || '', pathname: opts.pathname || '/examples/148_trainingCockpit.html', hash: '' },
    history: { replaceState(_state: unknown, _title: unknown, url: unknown) { historyLog.push(String(url)); } },
    URLSearchParams,
    // 手柄自检：navigator.getGamepads() 由测试注入假件（不给 = undefined，页面按「手柄未连接」处理）
    navigator: opts.navigator,
    // M5 联练加入模式：页面用全局 EventSource 订阅实时流；harness 里由测试注入假件（不给 = undefined，页面报「没有 EventSource」）
    EventSource: opts.eventSourceImpl,
    setInterval: (fn: any, ms?: number) => { const t = { fn, ms: Number(ms) || 0, on: true }; timers.push(t); if (t.ms > 0 && t.ms < 100) intervalLog.push('start'); return timers.length; },
    clearInterval: (id: any) => { const t = timers[Number(id) - 1]; if (t && t.on) { t.on = false; if (t.ms > 0 && t.ms < 100) intervalLog.push('stop'); } },
    setTimeout, clearTimeout, requestAnimationFrame: (cb: any) => { cb(); return 1; },
    fetch: opts.fetchImpl || (async () => { throw new Error('harness：未提供 fetchImpl'); }),
  };
  const names = Object.keys(values);
  const fn = new Function(...names, `${code}\n;return window.__M4_COCKPIT__;`);
  const hook = fn(...names.map((n) => values[n]));
  const runTimers = (ms: number) => {
    let n = 0;
    for (const t of timers) if (t.on && t.ms === ms) { t.fn(); n += 1; }
    return n;
  };
  return { ...dom, hook, intervals: () => timers.filter((t) => t.on && t.ms > 0 && t.ms < 100).length, intervalLog, timers: () => timers.map((t) => ({ ...t })), runTimers, historyLog };
}

const realFetch = globalThis.fetch;
/** 临时把 globalThis.fetch 换成假件（页面逻辑层缺省 fetchImpl 调的就是它），跑完 fn 必还原 */
export async function withFakeFetch<T>(fake: (...a: any[]) => Promise<any>, fn: () => Promise<T>): Promise<T> {
  (globalThis as any).fetch = fake;
  try { return await fn(); } finally { (globalThis as any).fetch = realFetch; }
}

// 只认「原样标签 / 协议」形状：被 esc() 实体化后的 &lt;img … onerror=…&gt; 是纯文本，不算泄漏
export const RAW_MARKERS = ['<img', '<svg', '<script', '<iframe', 'javascript:'];
export function rawLeaks(html: string): string[] {
  return RAW_MARKERS.filter((m) => html.includes(m));
}
