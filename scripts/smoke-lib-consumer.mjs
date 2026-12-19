#!/usr/bin/env node
/**
 * smoke-lib-consumer.mjs — dist-lib 打包产物「消费者视角」冒烟。
 *
 * 判定项（9 项，前两项是前置门）：
 *   build                   build:lib 成功（--no-build 跳过并恒真）
 *   artifacts               dist-lib 含 es(.mjs)/umd/types/worker chunk
 *   umdEmptySandbox         vm 空上下文加载 UMD 不抛错且挂上 CesiumGPU
 *   selfTest                反向自检：注入 TextDecoder 的 UMD 拷贝必须在空沙箱失败
 *   types                   消费者 .ts 以 tsc --strict 编译 dist-lib/types/index.d.ts
 *   esmNode                 Node 原生 `import()` dist-lib/cesiumgpu.es.mjs：11 个关键符号存在、
 *                           Viewer 是函数（验证 `.mjs` 命名与模块顶层无 DOM 硬依赖）
 *   esmBrowser              ESM 页（vite /@fs/ import dist-lib/cesiumgpu.es.mjs）：
 *                           navigator.gpu / Viewer 是函数 / new Viewer + initialize /
 *                           ≥1 帧 / destroy 无异常 / 页面无未捕获错误
 *   umdBrowser              UMD 页（<script> → window.CesiumGPU）同上
 *   browserNoCdpExceptions  浏览器全程无 Runtime.exceptionThrown
 *
 * 平台：需 Chrome/Edge（按平台默认路径，或 SMOKE_LIB_BROWSER 指定）。
 * Windows 全流程实证；Linux/macOS 走 Browser.close/kill 收尾并把进程扫描标记为
 * skipped（本平台跳过清理校验，未实测）。dist-lib 是固定共享输出，构建步骤
 * （不带 --no-build）会重建它——两个实例并发会互相覆盖；并发只允许 --no-build。
 *
 * Worker URL（P-A2 子路径部署安全）：两份 bundle 内都是相对字面量
 * './assets/sensorEncode.worker-*.js'（运行时由 src/sensors/workerUrl.ts 以库文件所在
 * 目录为基准解析，也可用 configureSensorWorkerUrl 覆盖）；artifacts 检查断言 ES/UMD
 * 双双存在且非根绝对，形态记录在 details.artifacts.esWorkerUrl / umdWorkerUrl
 * （workerUrl 保留为 ES 值）。
 *
 * Draco wasm（P0-1 真实资产兼容）：lib 构建经 vite.lib.config.ts 的 wasmLibAssetPlugin 把
 * `*.wasm?url` 发射成 dist-lib/assets/draco_decoder_gltf-*.wasm，bundle 内为相对字面量
 * './assets/draco_decoder_gltf-*.wasm'（artifacts 断言存在且非根绝对）。浏览器页内（ESM /
 * UMD 各一次）还要验证：未初始化调 DracoDecoder.decodePrimitive 抛带 initialize() 指引的
 * 清晰错误 → DracoDecoder.initialize() 以库文件目录为基准取到 wasm 并成功 → 坏载荷抛
 * DracoDecoder 错误（judgeBrowser 的 draco 检查）。
 *
 * 用法：node scripts/smoke-lib-consumer.mjs [--no-build] [--keep] [--self-test-early-fail]
 *   --no-build              跳过 build:lib，直接用现有 dist-lib
 *   --keep                  成功时也保留临时消费者工程（失败时默认保留，便于排查）
 *   --self-test-early-fail  在启动任何浏览器之前故意 throw（走同一条 finally 路径）；
 *                           自证早退不会误伤机器上其它 Chrome/Edge 进程
 * 输出：结构化 JSON 写 .omc/tmp/consumer-smoke/result.json；通过退出码 0，失败非 0。
 *   （--self-test-early-fail 的记录写 result.selftest.json，不覆盖 result.json 证据）
 */
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const IS_WIN = process.platform === 'win32';
// result.json 恒写稳定共享路径 .omc/tmp/consumer-smoke/result.json（主会话读）；
// 工作文件放按进程 mkdtemp 的 run 目录，两实例并发互不覆盖（构建步骤仍不可并发，见文件头）。
const RESULT_DIR = path.join(REPO, '.omc', 'tmp', 'consumer-smoke');
const TMP = (() => {
  // 干净检出 / 新环境下 .omc/tmp/consumer-smoke 尚无父目录，必须先递归建出来
  // （否则 mkdtempSync 直接 ENOENT；干净树门禁首次暴露的既有健壮性缺口）。
  fs.mkdirSync(RESULT_DIR, { recursive: true });
  return fs.mkdtempSync(path.join(RESULT_DIR, `run-${process.pid}-`));
})();
const DIST = path.join(REPO, 'dist-lib');
const ES_FILE = path.join(DIST, 'cesiumgpu.es.mjs');
const UMD_FILE = path.join(DIST, 'cesiumgpu.umd.js');
const TYPES_FILE = path.join(DIST, 'types', 'index.d.ts');
const RESULT_FILE = path.join(RESULT_DIR, 'result.json');
// --self-test-early-fail 的记录单独落盘：它恒为 pass:false，若写共享 result.json 会
// 把真跑留下的 pass:true 证据覆盖掉。
const SELFTEST_RESULT_FILE = path.join(RESULT_DIR, 'result.selftest.json');
const NO_BUILD = process.argv.includes('--no-build');
const KEEP = process.argv.includes('--keep');
const SELF_TEST_EARLY_FAIL = process.argv.includes('--self-test-early-fail');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// ── 通用工具（端口 / HTTP / 进程 / 体积统计）────────────────────────────────

function httpGetJson(url, timeoutMs = 3000) {
  return new Promise((resolve, reject) => {
    const req = http.get(url, (res) => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', (d) => { body += d; });
      res.on('end', () => {
        try { resolve({ status: res.statusCode, body, json: body ? JSON.parse(body) : null }); }
        catch { resolve({ status: res.statusCode, body, json: null }); }
      });
    });
    req.setTimeout(timeoutMs, () => req.destroy(new Error('timeout')));
    req.on('error', reject);
  });
}

async function waitHttp(url, timeoutMs, what) {
  const t0 = Date.now();
  let last = '';
  while (Date.now() - t0 < timeoutMs) {
    try {
      const res = await httpGetJson(url);
      if (res.status === 200) return res;
      last = `HTTP ${res.status}`;
    } catch (e) {
      last = e.message;
    }
    await sleep(250);
  }
  throw new Error(`等 ${what} 超时（${url}，最后状态：${last}）`);
}

function canBind(host, port) {
  return new Promise((resolve) => {
    const server = net.createServer();
    server.once('error', (err) => resolve(err.code !== 'EADDRINUSE'));
    server.listen({ port, host, exclusive: true }, () => server.close(() => resolve(true)));
  });
}

async function findFreePort(start, count = 50) {
  for (let port = start; port < start + count; port++) {
    const v4 = await canBind('127.0.0.1', port);
    const v6 = await canBind('::1', port);
    if (v4 && v6) return port;
  }
  throw new Error(`从 ${start} 起 ${count} 个端口都不空闲`);
}

function findBrowser() {
  // Windows 候选实测存在；darwin/linux 候选为通用默认值（未实测，见文件头平台说明）
  const candidates = (IS_WIN ? [
    process.env.SMOKE_LIB_BROWSER,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ] : process.platform === 'darwin' ? [
    process.env.SMOKE_LIB_BROWSER,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  ] : [
    process.env.SMOKE_LIB_BROWSER,
    'google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser',
  ]).filter(Boolean);
  for (const file of candidates) {
    // linux：PATH 里的浏览器名用 which 探测（未实测）；路径形态直接 existsSync
    if (file.includes('/') || file.includes('\\')) {
      if (fs.existsSync(file)) return file;
    } else if (spawnSync('which', [file], { encoding: 'utf8' }).status === 0) {
      return file;
    }
  }
  throw new Error('找不到 Chrome / Edge，可用 SMOKE_LIB_BROWSER 指定');
}

function isExited(proc) {
  return !proc || proc.exitCode !== null || proc.signalCode !== null || proc.__exited === true;
}

async function waitExited(proc, waitMs = 5000) {
  for (let i = 0; i < waitMs / 250 && !isExited(proc); i++) await sleep(250);
  return isExited(proc);
}

/** 递归统计目录体积：{ bytes, files, mb }。 */
function dirStats(dir) {
  let bytes = 0;
  let files = 0;
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else if (ent.isFile()) { files++; bytes += fs.statSync(p).size; }
    }
  };
  if (fs.existsSync(dir)) walk(dir);
  return { bytes, files, mb: +(bytes / 1048576).toFixed(2) };
}

/** 按「CommandLine 含完整 --user-data-dir=<绝对路径>」只匹配本脚本启动的浏览器。
 *  用 .Contains() 字面匹配而非 -like 通配符：仓库路径含 [ ] * ? 时 -like 会误配/漏配。
 *  空路径直接 skipped（什么都不查、什么都不杀）——这是早退路径不误杀全部 Chrome 的关键。 */
function chromeProcessesByProfile(profileDir) {
  if (!profileDir) return { pids: [], error: null, skipped: true };
  if (!IS_WIN) return { pids: [], error: null, skipped: true };
  const needle = '--user-data-dir=' + String(profileDir).replace(/'/g, "''");
  const script =
    'Get-CimInstance Win32_Process -Filter "Name=\'chrome.exe\' OR Name=\'msedge.exe\'" | ' +
    `Where-Object { $_.CommandLine -and $_.CommandLine.Contains('${needle}') } | ForEach-Object { $_.ProcessId }`;
  const res = spawnSync('powershell', ['-NoProfile', '-NonInteractive', '-Command', script],
    { encoding: 'utf8', timeout: 60000, windowsHide: true });
  const text = `${res.stdout || ''}\n${res.stderr || ''}`;
  const pids = text.split(/\r?\n/).map((s) => s.trim()).filter((s) => /^\d+$/.test(s)).map(Number);
  return { pids, error: res.status === 0 ? null : `powershell 退出码 ${res.status}：${text.slice(0, 300)}` };
}

// ── 极简 CDP 客户端（与 .omc/tmp/merge-verify/smoke-core.cjs 同一套）────────

class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 0;
    this.pending = new Map();
    this.listeners = new Map();
    this.closed = false;
    ws.addEventListener('message', (ev) => this.onMessage(ev.data));
    ws.addEventListener('close', () => {
      this.closed = true;
      for (const p of this.pending.values()) p.reject(new Error('CDP 连接已关闭'));
      this.pending.clear();
    });
  }

  static connect(url) {
    return new Promise((resolve, reject) => {
      // Node 22 起才有全局 WebSocket；老 Node 上显式报清晰错（ESLint no-undef 也认 globalThis 形式）。
      const WS = globalThis.WebSocket;
      if (typeof WS !== 'function') {
        reject(new Error('当前 Node 没有全局 WebSocket（需 Node >= 22，或以 --experimental-websocket 运行）'));
        return;
      }
      const ws = new WS(url);
      ws.addEventListener('open', () => resolve(new Cdp(ws)));
      ws.addEventListener('error', () => reject(new Error(`CDP 连接失败：${url}`)));
    });
  }

  onMessage(text) {
    const msg = JSON.parse(text);
    if (msg.id !== undefined) {
      const p = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      if (!p) return;
      if (msg.error) p.reject(new Error(`${p.method}: ${msg.error.message}`));
      else p.resolve(msg.result);
      return;
    }
    for (const handler of this.listeners.get(msg.method) || []) handler(msg.params);
  }

  on(method, handler) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(handler);
  }

  send(method, params = {}) {
    if (this.closed) return Promise.reject(new Error(`CDP 连接已关闭，发不出 ${method}`));
    const id = ++this.nextId;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`${method} 超时`));
        }
      }, 180000);
    });
  }
}

async function evaluate(cdp, expression) {
  const res = await cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (res.exceptionDetails) {
    const d = res.exceptionDetails;
    throw new Error(`页面求值异常：${(d.exception && d.exception.description) || d.text}`);
  }
  return res.result.value;
}

/** 轮询到 expr 严格为 true；导航途中求值抛错（上下文已销毁）算过渡态。 */
async function waitFor(cdp, timeoutMs, expr, what) {
  const t0 = Date.now();
  let last = null;
  for (;;) {
    last = await evaluate(cdp, expr).catch((e) => `求值抛错：${e.message}`);
    if (last === true) return;
    if (Date.now() - t0 >= timeoutMs) break;
    await sleep(250);
  }
  throw new Error(`等 ${what} 超时（${timeoutMs} ms），最后取值：${JSON.stringify(last).slice(0, 600)}`);
}

// ── vite / Chrome 进程与收尾 ────────────────────────────────────────────────

function startVite(port, configPath) {
  const proc = spawn(
    process.execPath,
    [path.join(REPO, 'node_modules', 'vite', 'bin', 'vite.js'), '--config', configPath,
      '--port', String(port), '--strictPort', '--host', '127.0.0.1'],
    { cwd: REPO, env: { ...process.env, BROWSER: 'none' }, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true },
  );
  let text = '';
  proc.stdout.on('data', (d) => { text += d; });
  proc.stderr.on('data', (d) => { text += d; });
  proc.on('exit', () => { proc.__exited = true; });
  proc.getLog = () => text;
  return proc;
}

function launchChrome(port, profile, browser) {
  const proc = spawn(browser, [
    '--headless=new',
    '--enable-unsafe-webgpu',
    '--no-sandbox',
    '--disable-gpu-sandbox',
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profile}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--window-size=1280,800',
    'about:blank',
  ], { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let stderr = '';
  proc.stderr.on('data', (d) => { stderr += d; });
  proc.on('exit', () => { proc.__exited = true; });
  proc.getStderr = () => stderr;
  return proc;
}

async function closeBrowser(cdp, chrome, profileDir) {
  const out = { chromeExited: false, chromeProcessesRemaining: null, killErrors: [], processScanSkipped: false, skipped: false };
  // 早退护栏：浏览器没启动（或 profile 目录未知）时绝不能往下走——否则进程扫描的
  // 通配符会退化成「匹配全部」，把机器上用户自己的 Chrome/Edge 全部杀掉。
  if (!chrome || !profileDir) {
    out.skipped = true;
    out.processScanSkipped = true;
    out.chromeExited = true;
    return out;
  }
  if (cdp && !cdp.closed) {
    await Promise.race([cdp.send('Page.navigate', { url: 'about:blank' }), sleep(3000)]).catch(() => {});
    await Promise.race([cdp.send('Browser.close'), sleep(8000)]).catch(() => {});
  }
  if (!(await waitExited(chrome, 30000))) {
    if (IS_WIN) {
      spawn('taskkill', ['/pid', String(chrome.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true });
    } else {
      chrome.kill('SIGKILL');
    }
    await waitExited(chrome, 10000);
  }
  // 按 profile 目录名扫残留进程：WebGPU 页面关闭慢，且 GPU 被别的会话占着时进程
  // 会先进「正在终止」状态（taskkill 报没有实例但 CIM 几十秒内仍列得出来）。
  let found = { pids: [], error: null };
  for (let round = 0; round < 20; round++) {
    found = chromeProcessesByProfile(profileDir);
    if (found.error) out.killErrors.push(found.error);
    if (found.pids.length === 0) break;
    if (round < 3) {
      for (const pid of found.pids) {
        try { process.kill(pid); }
        catch (e) { if (e.code !== 'ESRCH') out.killErrors.push(`kill ${pid}: ${e.message}`); }
      }
    }
    await sleep(2000);
  }
  found = chromeProcessesByProfile(profileDir);
  if (found.error) out.killErrors.push(found.error);
  out.chromeExited = isExited(chrome);
  out.chromeProcessesRemaining = IS_WIN ? found.pids.length : null;
  out.processScanSkipped = !IS_WIN;
  return out;
}

/** 导航到 url 并等 location.href 真的变成它（防止上一页的 __probeDone 被误读）。
 *  本机 Chrome 158 无头 + WebGPU 偶发「Network service crashed」：Page.navigate 会
 *  静默落空、文档停在 about:blank（smoke-core.cjs 同款坑），所以失败就重发导航。 */
async function navTo(cdp, url) {
  const t0 = Date.now();
  let lastNav = 0;
  let href = '';
  for (;;) {
    if (Date.now() - lastNav > 4000) {
      lastNav = Date.now();
      await cdp.send('Page.navigate', { url }).catch(() => {});
      await cdp.send('Page.bringToFront').catch(() => {});
    }
    href = await evaluate(cdp, 'location.href').catch(() => '');
    if (href === url) return;
    if (Date.now() - t0 > 30000) {
      throw new Error(`导航 30 s 未生效（期望 ${url}，location.href = ${JSON.stringify(href)}）`);
    }
    await sleep(300);
  }
}

// ── 离线检查：构建 / UMD 空沙箱 / 类型声明 / 反向自检 ────────────────────────

function runBuild() {
  const vite = spawnSync(process.execPath,
    [path.join(REPO, 'node_modules', 'vite', 'bin', 'vite.js'), 'build', '--config', 'vite.lib.config.ts'],
    { cwd: REPO, encoding: 'utf8', timeout: 300000, windowsHide: true });
  const viteOut = `${vite.stdout || ''}${vite.stderr || ''}`;
  if (vite.status !== 0) return { ok: false, output: `vite 退出码 ${vite.status}\n${viteOut}` };
  const tsc = spawnSync(process.execPath,
    [path.join(REPO, 'node_modules', 'typescript', 'bin', 'tsc'), '-p', 'tsconfig.lib.json'],
    { cwd: REPO, encoding: 'utf8', timeout: 300000, windowsHide: true });
  const tscOut = `${tsc.stdout || ''}${tsc.stderr || ''}`;
  return { ok: tsc.status === 0, output: `vite 退出码 ${vite.status}\n${viteOut}\ntsc 退出码 ${tsc.status}\n${tscOut}` };
}

/** 在空 vm 沙箱里加载 UMD 原文；返回不抛错、是否挂上 CesiumGPU、Viewer 是否函数。 */
function umdSandbox(file) {
  const code = fs.readFileSync(file, 'utf8');
  const ctx = vm.createContext({});
  try {
    vm.runInContext(code, ctx, { timeout: 8000 });
    const G = ctx.CesiumGPU;
    return { ok: true, global: !!G, viewerType: !!G && typeof G.Viewer === 'function', error: null };
  } catch (e) {
    return { ok: false, global: false, viewerType: false, error: `${e.name}: ${e.message}` };
  }
}

/** 反向自检用拷贝：在 UMD factory 体顶部（"use strict"; 之后）注入 new TextDecoder()。 */
function writeBrokenUmd(file) {
  const code = fs.readFileSync(file, 'utf8');
  const marker = '"use strict";';
  const i = code.indexOf(marker);
  const injected = '\nvar __broken = new TextDecoder();\n';
  const broken = i >= 0
    ? code.slice(0, i + marker.length) + injected + code.slice(i + marker.length)
    : injected + code;
  const dir = path.join(TMP, 'broken');
  fs.mkdirSync(dir, { recursive: true });
  const out = path.join(dir, 'cesiumgpu.umd.broken.js');
  fs.writeFileSync(out, broken);
  return out;
}

const CONSUMER_TS = `// 消费者视角：只用 dist-lib/types/index.d.ts 暴露的公开符号。
import { Viewer, Cartesian3, Color, HeadingPitchRoll, Transforms, DracoDecoder, configureDracoDecoder } from 'cesiumgpu';
import type { TileRectangle, DracoDecoderOptions } from 'cesiumgpu';

const p: Cartesian3 = new Cartesian3(1, 2, 3);
const c: Color = Color.RED;
const hpr: HeadingPitchRoll = new HeadingPitchRoll(0, 0, 0);
const frame = Transforms.eastNorthUpToFixedFrame(p);
declare const container: HTMLElement;
const viewer: Viewer = new Viewer(container);
const rect: TileRectangle | null = null;
const dracoOpts: DracoDecoderOptions = { wasmUrl: null };
configureDracoDecoder(dracoOpts);
const dracoReady: boolean = DracoDecoder.initialized;
viewer.destroy();
void [c, hpr, frame, rect, dracoReady];
`;

/** 写消费者 .ts + tsconfig（paths 指到 dist-lib/types/index.d.ts）并跑 tsc --strict。 */
function checkTypes() {
  const slash = (p) => p.replace(/\\/g, '/');
  const consumer = path.join(TMP, 'consumer.ts');
  const tsconfig = path.join(TMP, 'tsconfig.consumer.json');
  fs.writeFileSync(consumer, CONSUMER_TS);
  fs.writeFileSync(tsconfig, JSON.stringify({
    compilerOptions: {
      noEmit: true,
      strict: true,
      skipLibCheck: false,
      target: 'ES2020',
      module: 'ESNext',
      moduleResolution: 'bundler',
      lib: ['ES2020', 'DOM', 'DOM.Iterable'],
      types: ['@webgpu/types'],
      paths: { cesiumgpu: [slash(TYPES_FILE)] },
    },
    include: ['consumer.ts'],
  }, null, 2));
  const res = spawnSync(process.execPath,
    [path.join(REPO, 'node_modules', 'typescript', 'bin', 'tsc'), '-p', tsconfig],
    { cwd: TMP, encoding: 'utf8', timeout: 300000, windowsHide: true });
  const output = `${res.stdout || ''}${res.stderr || ''}`.trim();
  return { ok: res.status === 0, status: res.status, output: output.slice(-3000) };
}

/** Node 原生 ESM 消费：直接 `import()` dist-lib/cesiumgpu.es.mjs（不依赖打包器）。
 *  `.mjs` 扩展名让 Node ≥20 按原生 ESM 解析（仓库 package.json 无 `type` 字段，`.js` 会被按
 *  CJS 处理）；断言 11 个关键符号与 `typeof Viewer === 'function'`，同时验证模块顶层无
 *  DOM 硬依赖（在无 DOM 的 Node 进程里也能完成导入）。 */
const ESM_SYMBOLS = [
  'Viewer',
  'Cartesian3',
  'SceneTransforms',
  'CallbackProperty',
  'HeadingPitchRange',
  'HeadingPitchRoll',
  'Cesium3DTileFeature',
  'CylinderGeometry',
  'PathHistory',
  'EntityTracker',
  'Transforms',
];

async function checkEsmNode() {
  const out = {
    file: path.relative(REPO, ES_FILE).replace(/\\/g, '/'),
    ok: false,
    missing: [],
    viewerType: null,
    exportCount: null,
    error: null,
  };
  try {
    const mod = await import(pathToFileURL(ES_FILE).href);
    out.exportCount = Object.keys(mod).length;
    out.missing = ESM_SYMBOLS.filter((name) => mod[name] === undefined);
    out.viewerType = typeof mod.Viewer;
    out.ok = out.missing.length === 0 && out.viewerType === 'function';
  } catch (e) {
    out.error = String((e && (e.stack || e.message)) || e);
  }
  return out;
}

// ── 临时消费者工程（页面侧探针）────────────────────────────────────────────

const ERROR_HOOK = `<script>
window.__errors = [];
addEventListener('error', (e) => window.__errors.push(String((e && (e.message || e.error)) || 'error')));
addEventListener('unhandledrejection', (e) => window.__errors.push(String((e.reason && (e.reason.stack || e.reason.message || e.reason)) || e)));
</script>`;

/** 页面侧探针：取 Viewer → 构造 + initialize → 等 ≥1 帧 → destroy，全程记录异常；
 *  以及 Draco 解码器：未初始化错误 → initialize() 从库同目录取 wasm → 坏载荷错误。 */
function probeBody(viewerExpr, prelude, extraFields, dracoExpr) {
  return `
(async () => {
  try {
    const Viewer = ${viewerExpr};
    const hasGpu = !!navigator.gpu;
    const hasViewerExport = typeof Viewer === 'function';
    ${prelude}
    let frames = 0, device = false, destroyed = false, initError = null, destroyError = null;
    let viewer = null;
    try {
      viewer = new Viewer(document.getElementById('app'));
      await viewer.initialize();
      device = !!viewer.context.device;
      const hook = () => { frames++; };
      viewer.scene.frameHooks.push(hook);
      const t0 = performance.now();
      while (frames < 1 && performance.now() - t0 < 15000) {
        await new Promise((r) => requestAnimationFrame(r));
      }
      const i = viewer.scene.frameHooks.indexOf(hook);
      if (i !== -1) viewer.scene.frameHooks.splice(i, 1);
    } catch (e) {
      initError = String((e && (e.stack || e.message)) || e);
    }
    try { if (viewer) viewer.destroy(); destroyed = true; }
    catch (e) { destroyError = String((e && (e.stack || e.message)) || e); }
    // Draco：未初始化调 decodePrimitive → 带 initialize() 指引的清晰错误；
    // initialize() 以库文件所在目录为基准解析 './assets/draco_decoder_gltf-*.wasm' 并加载；
    // 坏载荷 → DracoDecoder 错误（不静默）。
    const DracoDecoder = ${dracoExpr};
    let dracoHasApi = !!(DracoDecoder && typeof DracoDecoder.decodePrimitive === 'function' && typeof DracoDecoder.initialize === 'function');
    let dracoUnconfiguredError = null, dracoInitialized = false, dracoInitError = null, dracoBadPayloadError = null;
    if (dracoHasApi) {
      try { DracoDecoder.decodePrimitive(new Uint8Array(4), {}); } catch (e) { dracoUnconfiguredError = String((e && e.message) || e); }
      try { await DracoDecoder.initialize(); dracoInitialized = DracoDecoder.initialized === true; }
      catch (e) { dracoInitError = String((e && (e.message || e)) || e); }
      if (dracoInitialized) {
        try { DracoDecoder.decodePrimitive(new Uint8Array(8), { POSITION: 0 }); } catch (e) { dracoBadPayloadError = String((e && e.message) || e); }
      }
    }
    window.__probe = { hasGpu, hasViewerExport, frames, device, destroyed, initError, destroyError,
      dracoHasApi, dracoUnconfiguredError, dracoInitialized, dracoInitError, dracoBadPayloadError,
      errors: window.__errors.slice()${extraFields} };
  } catch (e) {
    window.__probe = { fatal: String((e && (e.stack || e.message)) || e), errors: window.__errors.slice() };
  }
  window.__probeDone = true;
})();
`;
}

function esmHtml(esUrl) {
  return `<!doctype html><html><head><meta charset="utf-8"><title>esm-consumer</title>
<style>html,body{margin:0;height:100%}#app{width:960px;height:640px;display:block}</style></head><body>
<div id="app"></div>
${ERROR_HOOK}
<script type="module">
const __mod = await import(${JSON.stringify(esUrl)});
${probeBody('__mod.Viewer', '', '', '__mod.DracoDecoder')}
</script></body></html>`;
}

function umdHtml(umdUrl) {
  return `<!doctype html><html><head><meta charset="utf-8"><title>umd-consumer</title>
<style>html,body{margin:0;height:100%}#app{width:960px;height:640px;display:block}</style></head><body>
<div id="app"></div>
<script src=${JSON.stringify(umdUrl)}></script>
${ERROR_HOOK}
<script>
${probeBody('window.CesiumGPU && window.CesiumGPU.Viewer', 'const hasGlobal = !!window.CesiumGPU;', ', hasGlobal', 'window.CesiumGPU && window.CesiumGPU.DracoDecoder')}
</script></body></html>`;
}

/** 生成临时消费者工程（html + vite 配置）；root 指向 TMP，/@fs/ 允许读 dist-lib。 */
function writeConsumerProject() {
  const slash = (p) => p.replace(/\\/g, '/');
  const esUrl = `/@fs/${slash(ES_FILE)}`;
  const umdUrl = `/@fs/${slash(UMD_FILE)}`;
  fs.writeFileSync(path.join(TMP, 'esm.html'), esmHtml(esUrl));
  fs.writeFileSync(path.join(TMP, 'umd.html'), umdHtml(umdUrl));
  fs.writeFileSync(path.join(TMP, 'vite.config.mjs'), `import { defineConfig } from 'vite';
export default defineConfig({
  root: ${JSON.stringify(slash(TMP))},
  appType: 'mpa',
  logLevel: 'warn',
  optimizeDeps: { noDiscovery: true },
  // 消费者工程放在 dist-lib 外面，必须允许 /@fs/ 读仓库里的产物
  server: { host: '127.0.0.1', strictPort: true, fs: { strict: false } },
});
`);
  return { esUrl, umdUrl, configPath: path.join(TMP, 'vite.config.mjs') };
}

// ── 浏览器检查（1 ESM / 2 UMD）──────────────────────────────────────────────

function judgeBrowser(probe, requireGlobal) {
  if (!probe || probe.fatal) {
    return { checks: { ran: false, fatal: probe ? probe.fatal : 'probe 未写回' }, pass: false, probe: probe || null };
  }
  const checks = {
    hasGpu: probe.hasGpu === true,
    viewerType: probe.hasViewerExport === true,
    device: probe.device === true,
    rendered: typeof probe.frames === 'number' && probe.frames >= 1,
    destroyed: probe.destroyed === true,
    noInitError: !probe.initError,
    noDestroyError: !probe.destroyError,
    noPageErrors: Array.isArray(probe.errors) && probe.errors.length === 0,
    // Draco：导出存在 / 未初始化错误带指引 / 从库同目录资产 initialize 成功 / 坏载荷显式报错
    dracoApi: probe.dracoHasApi === true,
    dracoUnconfiguredError: typeof probe.dracoUnconfiguredError === 'string'
      && /DracoDecoder\.initialize\(\)/.test(probe.dracoUnconfiguredError),
    dracoReady: probe.dracoInitialized === true && !probe.dracoInitError,
    dracoBadPayload: typeof probe.dracoBadPayloadError === 'string'
      && /corrupt or unsupported Draco payload/.test(probe.dracoBadPayloadError),
  };
  if (requireGlobal) checks.global = probe.hasGlobal === true;
  return { checks, pass: Object.values(checks).every(Boolean), probe };
}

async function runBrowser(env, result, project) {
  const cdpErrors = [];
  result.details.browser = { cdpErrors, esm: null, umd: null };

  const port = await findFreePort(5183);
  result.details.browser.vitePort = port;
  env.vite = startVite(port, project.configPath);
  await waitHttp(`http://127.0.0.1:${port}/esm.html`, 60000, 'vite 消费者工程');

  const browser = findBrowser();
  result.details.browser.browser = browser;
  const debugPort = await findFreePort(9400 + (process.pid % 500));
  env.profileLeaf = `profile-smoke-lib-${process.pid}`;
  env.profile = path.join(TMP, env.profileLeaf);
  fs.mkdirSync(env.profile, { recursive: true });
  env.chrome = launchChrome(debugPort, env.profile, browser);
  const version = await waitHttp(`http://127.0.0.1:${debugPort}/json/version`, 40000, 'Chrome 远程调试端口');
  result.details.browser.browserVersion = version.json && version.json.Browser;
  const list = await waitHttp(`http://127.0.0.1:${debugPort}/json/list`, 10000, 'Chrome 页面列表');
  const page = (list.json || []).find((t) => t.type === 'page');
  if (!page) throw new Error('Chrome 没有 page 目标');
  env.cdp = await Cdp.connect(page.webSocketDebuggerUrl);
  const cdp = env.cdp;
  cdp.on('Runtime.exceptionThrown', (p) => {
    const d = p.exceptionDetails || {};
    cdpErrors.push(`${((d.exception && d.exception.description) || d.text || '').slice(0, 500)}`);
  });
  await cdp.send('Runtime.enable');
  await cdp.send('Page.enable');

  const base = `http://127.0.0.1:${port}`;
  await navTo(cdp, `${base}/esm.html`);
  await waitFor(cdp, 60000, 'window.__probeDone === true', 'ESM 消费者探针');
  result.details.browser.esm = judgeBrowser(await evaluate(cdp, 'window.__probe'), false);
  result.checks.esmBrowser = result.details.browser.esm.pass;
  await navTo(cdp, 'about:blank');
  await sleep(500);

  await navTo(cdp, `${base}/umd.html`);
  await waitFor(cdp, 60000, 'window.__probeDone === true', 'UMD 消费者探针');
  result.details.browser.umd = judgeBrowser(await evaluate(cdp, 'window.__probe'), true);
  result.checks.umdBrowser = result.details.browser.umd.pass;
  await navTo(cdp, 'about:blank');

  result.checks.browserNoCdpExceptions = cdpErrors.length === 0;
}

// ── 主流程 ──────────────────────────────────────────────────────────────────

const CHECK_KEYS = ['build', 'artifacts', 'umdEmptySandbox', 'selfTest', 'types', 'esmNode',
  'esmBrowser', 'umdBrowser', 'browserNoCdpExceptions'];

async function main() {
  fs.mkdirSync(TMP, { recursive: true });
  const env = { vite: null, chrome: null, cdp: null, profile: null, profileLeaf: '' };
  const startedAt = Date.now();
  const result = {
    startedAt: new Date(startedAt).toISOString(),
    node: process.version,
    noBuild: NO_BUILD,
    checks: {},
    build: {},
    distLib: null,
    details: {},
    cleanup: null,
    fatal: null,
    pass: false,
  };
  const rel = (p) => path.relative(REPO, p).replace(/\\/g, '/');
  result.details.runDir = rel(TMP);

  try {
    if (SELF_TEST_EARLY_FAIL) throw new Error('self-test: 故意早退（验证 finally 不误杀无关 Chrome）');
    if (!NO_BUILD) {
      const t0 = Date.now();
      const build = runBuild();
      result.build = { skipped: false, ms: Date.now() - t0, ok: build.ok, output: build.output.slice(-4000) };
    } else {
      result.build = { skipped: true, ms: 0, ok: true };
    }
    result.checks.build = result.build.ok === true;

    const worker = fs.existsSync(path.join(DIST, 'assets'))
      ? fs.readdirSync(path.join(DIST, 'assets')).filter((f) => /^sensorEncode\.worker-.*\.js$/.test(f))
      : [];
    const dracoWasmFiles = fs.existsSync(path.join(DIST, 'assets'))
      ? fs.readdirSync(path.join(DIST, 'assets')).filter((f) => /^draco_decoder_gltf-.*\.wasm$/.test(f))
      : [];
    const esText = fs.existsSync(ES_FILE) ? fs.readFileSync(ES_FILE, 'utf8') : '';
    const umdText = fs.existsSync(UMD_FILE) ? fs.readFileSync(UMD_FILE, 'utf8') : '';
    const esWorkerUrl = (esText.match(/(["'`])([^"'`]*sensorEncode\.worker-[^"'`]*)\1/) || [])[2] || null;
    const umdWorkerUrl = (umdText.match(/(["'`])([^"'`]*sensorEncode\.worker-[^"'`]*)\1/) || [])[2] || null;
    const esDracoWasmUrl = (esText.match(/(["'`])([^"'`]*draco_decoder_gltf-[^"'`]*\.wasm)\1/) || [])[2] || null;
    const umdDracoWasmUrl = (umdText.match(/(["'`])([^"'`]*draco_decoder_gltf-[^"'`]*\.wasm)\1/) || [])[2] || null;
    const isRootAbsolute = (url) => (url ? url.startsWith('/') : null);
    result.details.artifacts = {
      es: fs.existsSync(ES_FILE), umd: fs.existsSync(UMD_FILE), types: fs.existsSync(TYPES_FILE), worker,
      workerUrl: esWorkerUrl,
      esWorkerUrl,
      umdWorkerUrl,
      workerUrlRootAbsolute: isRootAbsolute(esWorkerUrl),
      esWorkerUrlRootAbsolute: isRootAbsolute(esWorkerUrl),
      umdWorkerUrlRootAbsolute: isRootAbsolute(umdWorkerUrl),
      dracoWasm: {
        files: dracoWasmFiles,
        esWasmUrl: esDracoWasmUrl,
        umdWasmUrl: umdDracoWasmUrl,
        esWasmUrlRootAbsolute: isRootAbsolute(esDracoWasmUrl),
        umdWasmUrlRootAbsolute: isRootAbsolute(umdDracoWasmUrl),
      },
    };
    const workerUrlsRelative = esWorkerUrl !== null && umdWorkerUrl !== null
      && !esWorkerUrl.startsWith('/') && !umdWorkerUrl.startsWith('/');
    const dracoWasmUrlsRelative = esDracoWasmUrl !== null && umdDracoWasmUrl !== null
      && !esDracoWasmUrl.startsWith('/') && !umdDracoWasmUrl.startsWith('/');
    result.checks.artifacts = result.details.artifacts.es && result.details.artifacts.umd
      && result.details.artifacts.types && worker.length > 0 && workerUrlsRelative
      && dracoWasmFiles.length > 0 && dracoWasmUrlsRelative;
    result.distLib = dirStats(DIST);
    if (!result.checks.artifacts) {
      const missing = !result.details.artifacts.es || !result.details.artifacts.umd || !result.details.artifacts.types || worker.length === 0;
      throw new Error(!workerUrlsRelative
        ? `worker URL 非相对字面量（子路径部署会 404）：es=${esWorkerUrl} umd=${umdWorkerUrl}`
        : !(dracoWasmFiles.length > 0 && dracoWasmUrlsRelative)
          ? `Draco wasm 资产缺失或非相对字面量（子路径部署会 404）：files=${JSON.stringify(dracoWasmFiles)} es=${esDracoWasmUrl} umd=${umdDracoWasmUrl}`
          : missing
            ? 'dist-lib 缺产物（先跑 build:lib，或去掉 --no-build）'
            : `artifacts 检查未通过：${JSON.stringify(result.details.artifacts)}`);
    }

    const sandbox = umdSandbox(UMD_FILE);
    result.details.umdEmptySandbox = sandbox;
    result.checks.umdEmptySandbox = sandbox.ok === true && sandbox.global === true && sandbox.viewerType === true;

    const brokenFile = writeBrokenUmd(UMD_FILE);
    const broken = umdSandbox(brokenFile);
    result.details.selfTest = { file: rel(brokenFile), rejected: broken.ok === false, error: broken.error };
    result.checks.selfTest = broken.ok === false && /TextDecoder/.test(broken.error || '');

    const types = checkTypes();
    result.details.types = types;
    result.checks.types = types.ok === true;

    const esmNode = await checkEsmNode();
    result.details.esmNode = esmNode;
    result.checks.esmNode = esmNode.ok === true;

    const project = writeConsumerProject();
    await runBrowser(env, result, project);
  } catch (e) {
    result.fatal = String((e && e.stack) || e);
  } finally {
    const closed = await closeBrowser(env.cdp, env.chrome, env.profile)
      .catch((e) => ({ chromeExited: false, chromeProcessesRemaining: null, killErrors: [String(e)], processScanSkipped: true }));
    if (env.vite && !isExited(env.vite)) {
      env.vite.kill();
      await waitExited(env.vite, 5000);
    }
    if (env.vite && env.vite.getLog && result.fatal) result.details.viteLog = String(env.vite.getLog()).slice(-2000);
    if (env.chrome && env.chrome.getStderr && result.fatal) {
      result.details.chromeStderr = String(env.chrome.getStderr()).slice(-2000);
    }
    if (env.profile) {
      for (let i = 0; i < 60; i++) {
        try { fs.rmSync(env.profile, { recursive: true, force: true }); break; }
        catch { await sleep(500); }
      }
    }
    const vitePort = result.details.browser ? result.details.browser.vitePort : null;
    result.cleanup = {
      chromeExited: closed.chromeExited,
      chromeProcessesRemaining: closed.chromeProcessesRemaining,
      processScanSkipped: closed.processScanSkipped === true,
      killErrors: closed.killErrors,
      viteExited: !env.vite || isExited(env.vite),
      vitePortFree: vitePort === null ? null : await canBind('127.0.0.1', vitePort),
      profileRemoved: !env.profile || !fs.existsSync(env.profile),
    };
    // 失败或 --keep 时保留 run 目录便于排查；成功且未 --keep 时整个 run 目录清掉（result.json 始终保留）
    if (!KEEP && !result.fatal) {
      try {
        fs.rmSync(TMP, { recursive: true, force: true });
        result.cleanup.runDirRemoved = !fs.existsSync(TMP);
      } catch (e) {
        result.cleanup.runDirRemoved = false;
        result.cleanup.runDirRemoveError = String((e && e.message) || e);
      }
    }
    // --self-test-early-fail: browser never started, so the run dir is empty;
    // delete it right away instead of leaving residue next to result.json.
    if (SELF_TEST_EARLY_FAIL && fs.existsSync(TMP)) {
      try {
        fs.rmSync(TMP, { recursive: true, force: true });
        result.cleanup.selfTestRunDirRemoved = !fs.existsSync(TMP);
      } catch (e) {
        result.cleanup.selfTestRunDirRemoved = false;
        result.cleanup.selfTestRunDirRemoveError = String((e && e.message) || e);
      }
    }
  }

  for (const key of CHECK_KEYS) if (result.checks[key] !== true) result.checks[key] = false;
  const allChecks = CHECK_KEYS.every((k) => result.checks[k] === true);
  const c = result.cleanup || {};
  const cleanupOk = c.chromeExited === true
    && (c.processScanSkipped === true || c.chromeProcessesRemaining === 0)
    && c.viteExited === true && c.vitePortFree !== false && c.profileRemoved === true
    && c.runDirRemoved !== false
    && Array.isArray(c.killErrors) && c.killErrors.length === 0;
  result.pass = result.fatal === null && allChecks && cleanupOk;
  result.durationMs = Date.now() - startedAt;
  const resultFile = SELF_TEST_EARLY_FAIL ? SELFTEST_RESULT_FILE : RESULT_FILE;
  fs.writeFileSync(resultFile, JSON.stringify(result, null, 2));

  console.log('[smoke-lib] ' + JSON.stringify({
    pass: result.pass,
    checks: result.checks,
    buildMs: result.build.ms,
    distLib: result.distLib,
    cleanup: result.cleanup,
    fatal: result.fatal ? result.fatal.split('\n')[0] : null,
  }));
  console.log(`[smoke-lib] selfTest: ${result.checks.selfTest ? 'ok' : 'FAILED'}`);
  if (result.fatal) console.error('[smoke-lib] fatal: ' + result.fatal);
  console.log(`[smoke-lib] result → ${rel(resultFile)}`);
  process.exit(result.pass ? 0 : 1);
}

main().catch((e) => {
  console.error('[smoke-lib] 顶层异常:', e && (e.stack || e));
  process.exit(2);
});







