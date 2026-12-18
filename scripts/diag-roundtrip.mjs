#!/usr/bin/env node
/**
 * diag-roundtrip.mjs — 真机三轮创建/销毁 + 诊断归零验证（可选 npm script，不进 gate）。
 *
 * 前置：本机 Chrome/Edge（按平台默认路径，或 DIAG_BROWSER 每个候选优先）；需要真 WebGPU
 * （--enable-unsafe-webgpu 无头 WebGPU，本机 Chrome 158 有先例：scripts/smoke-lib-consumer.mjs）。
 *
 * 流程：临时 vite 工程（root=TMP）经 /@fs/ 直跑仓库源码 src/index.ts（不 build），
 * CDP 连接无头 Chrome，页面探针跑 3 轮：
 *   new Viewer → initialize → 加 1 个真 Primitive + 1 个实体 → 断言 getDiagnostics 非零
 *   → destroy → 断言全零 + leaks/errors 空 → 再次 getDiagnostics 幂等。
 * 输出 JSON（ok / rounds / errors）写 .omc/tmp/diag-roundtrip/result.json，
 * 通过退出码 0，失败 1。用法：node scripts/diag-roundtrip.mjs [--keep]
 *   --keep  成功时也保留临时工程（失败时默认保留）
 */
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const IS_WIN = process.platform === 'win32';
const RESULT_DIR = path.join(REPO, '.omc', 'tmp', 'diag-roundtrip');
const TMP = (() => {
  // mkdtemp 要求父目录已存在：首跑时 .omc/tmp/diag-roundtrip 还不存在，先建 RESULT_DIR 本身。
  fs.mkdirSync(RESULT_DIR, { recursive: true });
  return fs.mkdtempSync(path.join(RESULT_DIR, `run-${process.pid}-`));
})();
const RESULT_FILE = path.join(RESULT_DIR, 'result.json');
const KEEP = process.argv.includes('--keep');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// ── 通用工具（端口 / HTTP / 浏览器定位；照 scripts/smoke-lib-consumer.mjs）──

function httpGetJson(url, timeoutMs = 3000) {
  return new Promise((resolve, reject) => {
    const req = http.get(url, (res) => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', (d) => { body += d; });
      res.on('end', () => {
        try { resolve({ status: res.statusCode, json: body ? JSON.parse(body) : null }); }
        catch { resolve({ status: res.statusCode, json: null }); }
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
  const candidates = (IS_WIN ? [
    process.env.DIAG_BROWSER,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ] : process.platform === 'darwin' ? [
    process.env.DIAG_BROWSER,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ] : [
    process.env.DIAG_BROWSER,
    'google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser',
  ]).filter(Boolean);
  for (const file of candidates) {
    if (file.includes('/') || file.includes('\\')) {
      if (fs.existsSync(file)) return file;
    } else if (spawnSync('which', [file], { encoding: 'utf8' }).status === 0) {
      return file;
    }
  }
  throw new Error('找不到 Chrome / Edge，可用 DIAG_BROWSER 指定');
}

// ── 极简 CDP 客户端（与 scripts/smoke-lib-consumer.mjs 同一套）──────────────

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
    this.listeners.set(method, [handler]);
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

/** 导航到 url 并等 location.href 真的变成它（本机 Chrome 无头 WebGPU 偶发导航静默落空）。 */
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

// ── vite / Chrome 进程 ──────────────────────────────────────────────────────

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

function isExited(proc) {
  return !proc || proc.exitCode !== null || proc.signalCode !== null || proc.__exited === true;
}

async function waitExited(proc, waitMs = 5000) {
  for (let i = 0; i < waitMs / 250 && !isExited(proc); i++) await sleep(250);
  return isExited(proc);
}

/** 按「CommandLine 含完整 --user-data-dir=<绝对路径>」只匹配本脚本启动的浏览器（空路径 = skipped）。 */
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

async function closeBrowser(cdp, chrome, profileDir) {
  const out = { chromeExited: false, chromeProcessesRemaining: null, killErrors: [], processScanSkipped: false, skipped: false };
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
    if (IS_WIN) spawn('taskkill', ['/pid', String(chrome.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true });
    else chrome.kill('SIGKILL');
    await waitExited(chrome, 10000);
  }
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

// ── 临时页面工程（页面侧探针）──────────────────────────────────────────────

const ERROR_HOOK = `<script>
window.__errors = [];
addEventListener('error', (e) => window.__errors.push(String((e && (e.message || e.error)) || 'error')));
addEventListener('unhandledrejection', (e) => window.__errors.push(String((e.reason && (e.reason.stack || e.reason.message || e.reason)) || e)));
</script>`;

/** 页面探针：3 轮 new Viewer → initialize → 加 primitive + 实体 → 断言 → destroy → 全零 + 幂等。 */
function probeScript(srcUrl) {
  return `
(async () => {
  const out = { rounds: [], fatal: null };
  try {
    const { Viewer, Primitive, Cartesian3 } = await import(${JSON.stringify(srcUrl)});
    const app = document.getElementById('app');
    for (let round = 1; round <= 3; round++) {
      const failures = [];
      const check = (cond, msg) => { if (!cond) failures.push(msg); };
      const viewer = new Viewer(app);
      await viewer.initialize();
      viewer.scene.addPrimitive(new Primitive(viewer.context, {
        vertices: new Float32Array([0,0,0, 0,1,0, 0,0, 1,0,0, 0,1,0, 0,0, 0,1,0, 0,1,0, 0,0]),
        indices: new Uint32Array([0, 1, 2]),
      }));
      viewer.scene.entities.add({ id: 'diag-' + round, position: new Cartesian3(0, 0, 2), point: { pixelSize: 8 } });

      const live = viewer.getDiagnostics();
      check(live.viewer.destroyed === false, 'live.viewer.destroyed');
      check(live.scene.initialized === true, 'live.scene.initialized');
      check(live.scene.renderPasses >= 6, 'live.scene.renderPasses=' + live.scene.renderPasses);
      check(live.scene.primitives.opaque === 1, 'live.primitives.opaque=' + live.scene.primitives.opaque);
      check(live.scene.primitives.transparent === 0, 'live.primitives.transparent');
      check(live.scene.entities === 1, 'live.entities=' + live.scene.entities);
      check(typeof live.scene.taa === 'boolean', 'live.taa 类型');
      check(live.scene.leaks.length === 0, 'live.leaks=' + JSON.stringify(live.scene.leaks));
      check(live.scene.errors.length === 0, 'live.errors=' + JSON.stringify(live.scene.errors));

      viewer.destroy();
      const dead = viewer.getDiagnostics();
      const zeroFields = ['renderPasses', 'entities', 'imageryLayers', 'tilesets', 'splats',
        'effects', 'localLights', 'postProcessStages', 'readinessWaiters'];
      check(dead.viewer.destroyed === true, 'dead.viewer.destroyed');
      check(dead.scene.destroyed === true, 'dead.scene.destroyed');
      check(dead.scene.initialized === false, 'dead.scene.initialized');
      for (const f of zeroFields) check(dead.scene[f] === 0, 'dead.' + f + '=' + dead.scene[f]);
      check(dead.scene.primitives.opaque === 0, 'dead.primitives.opaque');
      check(dead.scene.primitives.transparent === 0, 'dead.primitives.transparent');
      check(dead.scene.taa === false, 'dead.taa');
      check(dead.scene.shadow === false, 'dead.shadow');
      check(dead.scene.leaks.length === 0, 'dead.leaks=' + JSON.stringify(dead.scene.leaks));
      check(dead.scene.errors.length === 0, 'dead.errors=' + JSON.stringify(dead.scene.errors));

      viewer.destroy(); // 幂等：第二次不抛、结果不变
      const again = viewer.getDiagnostics();
      check(JSON.stringify(again) === JSON.stringify(dead), 'destroy 幂等（二次快照不同）');

      out.rounds.push({ round, live: live.scene, dead: dead.scene, ok: failures.length === 0, failures });
    }
  } catch (e) {
    out.fatal = String((e && (e.stack || e.message)) || e);
  }
  out.pageErrors = window.__errors.slice();
  window.__diag = out;
  window.__diagDone = true;
})();
`;
}

function writeDiagProject() {
  const slash = (p) => p.replace(/\\/g, '/');
  const srcUrl = `/@fs/${slash(path.join(REPO, 'src', 'index.ts'))}`;
  const html = `<!doctype html><html><head><meta charset="utf-8"><title>diag-roundtrip</title>
<style>html,body{margin:0;height:100%}#app{width:960px;height:640px;display:block}</style></head><body>
<div id="app"></div>
${ERROR_HOOK}
<script type="module">
${probeScript(srcUrl)}
</script></body></html>`;
  fs.writeFileSync(path.join(TMP, 'diag.html'), html);
  fs.writeFileSync(path.join(TMP, 'vite.config.mjs'), `import { defineConfig } from 'vite';
export default defineConfig({
  root: ${JSON.stringify(slash(TMP))},
  appType: 'mpa',
  logLevel: 'warn',
  // draco3dgltf 解码胶水是 CJS：temp root 下 noDiscovery 不会自动预打包它，必须显式
  // include（裸包名经别名解析到仓库 node_modules）。否则冷缓存下 vite 以 /@fs 直接提供
  // CJS 文件，Chrome 报 "does not provide an export named 'default'"（2026-12-18 暴露）。
  resolve: { alias: { draco3dgltf: ${JSON.stringify(slash(path.join(REPO, 'node_modules', 'draco3dgltf')))} } },
  optimizeDeps: { noDiscovery: true, include: ['draco3dgltf/draco_decoder_gltf_nodejs.js'] },
  server: { host: '127.0.0.1', strictPort: true, fs: { strict: false },
    watch: { ignored: ['**/profile-diag-*/**'] } },
  plugins: [{
    name: 'wgsl-loader',
    transform(src, id) {
      if (id.endsWith('.wgsl')) return { code: 'export default ' + JSON.stringify(src) + ';', map: null };
      return undefined;
    },
  }],
});
`);
  return { pageUrl: '/diag.html', configPath: path.join(TMP, 'vite.config.mjs') };
}

// ── 主流程 ──────────────────────────────────────────────────────────────────

async function main() {
  // TMP 已由顶层 mkdtemp 创建（RESULT_DIR 一并建好）；这里无需再 mkdir。
  const env = { vite: null, chrome: null, cdp: null, profile: null };
  const startedAt = Date.now();
  const result = {
    startedAt: new Date(startedAt).toISOString(),
    node: process.version,
    ok: false,
    rounds: null,
    pageErrors: null,
    cdpErrors: null,
    cleanup: null,
    cleanupExtra: null,
    fatal: null,
    durationMs: 0,
  };

  try {
    const port = await findFreePort(5230);
    const project = writeDiagProject();
    env.vite = startVite(port, project.configPath);
    await waitHttp(`http://127.0.0.1:${port}/diag.html`, 60000, 'vite diag 工程');

    const browser = findBrowser();
    const debugPort = await findFreePort(9400 + (process.pid % 500));
    env.profile = path.join(TMP, `profile-diag-${process.pid}`);
    fs.mkdirSync(env.profile, { recursive: true });
    env.chrome = launchChrome(debugPort, env.profile, browser);
    await waitHttp(`http://127.0.0.1:${debugPort}/json/version`, 40000, 'Chrome 远程调试端口');
    const list = await waitHttp(`http://127.0.0.1:${debugPort}/json/list`, 10000, 'Chrome 页面列表');
    const page = (list.json || []).find((t) => t.type === 'page');
    if (!page) throw new Error('Chrome 没有 page 目标');

    env.cdp = await Cdp.connect(page.webSocketDebuggerUrl);
    const cdpErrors = [];
    env.cdp.on('Runtime.exceptionThrown', (p) => {
      const d = p.exceptionDetails || {};
      cdpErrors.push(String(((d.exception && d.exception.description) || d.text || '')).slice(0, 500));
    });
    await env.cdp.send('Runtime.enable');
    await env.cdp.send('Page.enable');

    await navTo(env.cdp, `http://127.0.0.1:${port}/diag.html`);
    await waitFor(env.cdp, 60000, 'window.__diagDone === true', '诊断探针');

    const diag = await evaluate(env.cdp, 'window.__diag');
    if (!diag) throw new Error('页面探针未产出 window.__diag（Runtime.evaluate 返回空）');
    if (diag.fatal != null) result.fatal = diag.fatal; // 页面级致命错误回填（保堆栈；失败默认保留 TMP）
    result.rounds = diag.rounds;
    result.pageErrors = diag.pageErrors;
    result.cdpErrors = cdpErrors;
    const roundsOk = Array.isArray(diag.rounds) && diag.rounds.length === 3
      && diag.rounds.every((r) => r.ok === true);
    result.ok = roundsOk && result.fatal == null
      && Array.isArray(diag.pageErrors) && diag.pageErrors.length === 0
      && cdpErrors.length === 0;
  } catch (e) {
    result.fatal = String((e && e.stack) || e);
  } finally {
    const closed = await closeBrowser(env.cdp, env.chrome, env.profile)
      .catch((e) => ({ chromeExited: false, chromeProcessesRemaining: null, killErrors: [String(e)], processScanSkipped: true }));
    if (env.vite && !isExited(env.vite)) {
      env.vite.kill();
      await waitExited(env.vite, 5000);
    }
    if (env.vite && env.vite.getLog && result.fatal) {
      result.details = { viteLog: String(env.vite.getLog()).slice(-2000) };
    }
    if (env.chrome && env.chrome.getStderr && result.fatal) {
      result.details = { ...(result.details || {}), chromeStderr: String(env.chrome.getStderr()).slice(-2000) };
    }
    if (env.profile) {
      for (let i = 0; i < 60; i++) {
        try { fs.rmSync(env.profile, { recursive: true, force: true }); break; }
        catch { await sleep(500); }
      }
    }
    if (!KEEP && result.ok) { // 失败默认保留复现目录（--keep 强制保留）；仅成功才清
      try {
        fs.rmSync(TMP, { recursive: true, force: true });
        result.cleanupExtra = { runDirRemoved: !fs.existsSync(TMP) };
      } catch (e) {
        result.cleanupExtra = { runDirRemoved: false, error: String((e && e.message) || e) };
      }
    }
    result.cleanup = {
      chromeExited: closed.chromeExited,
      chromeProcessesRemaining: closed.chromeProcessesRemaining,
      processScanSkipped: closed.processScanSkipped === true,
      killErrors: closed.killErrors,
      viteExited: !env.vite || isExited(env.vite),
      profileRemoved: !env.profile || !fs.existsSync(env.profile),
    };
  }

  result.durationMs = Date.now() - startedAt;
  fs.writeFileSync(RESULT_FILE, JSON.stringify(result, null, 2));
  console.log('[diag-roundtrip] ' + JSON.stringify({
    ok: result.ok,
    rounds: (result.rounds || []).map((r) => ({ round: r.round, ok: r.ok, failures: r.failures })),
    pageErrors: result.pageErrors,
    cdpErrors: result.cdpErrors,
    fatal: result.fatal ? result.fatal.split('\n')[0] : null,
    cleanup: result.cleanup,
  }, null, 2));
  console.log(`[diag-roundtrip] result → ${path.relative(REPO, RESULT_FILE)}`);
  process.exit(result.ok ? 0 : 1);
}

main().catch((e) => {
  console.error('[diag-roundtrip] 顶层异常:', e && (e.stack || e));
  process.exit(2);
});

