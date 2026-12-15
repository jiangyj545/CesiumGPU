/**
 * harness.mjs — e2e 套件公共骨架（vite 临时服务 + CDP 连本机 Chrome + 独占 profile 的安全清理）。
 *
 * 骨架与 scripts/diag-roundtrip.mjs / scripts/smoke-lib-consumer.mjs 同一套（不改动这两个脚本本身）：
 * - vite 用仓库根 vite.config.ts（root='.'、publicDir='public'），BROWSER=none 压掉自动开浏览器；
 * - Chrome 无头 + --enable-unsafe-webgpu，独占 --user-data-dir profile（失败保留复现目录）；
 * - 清理只杀「CommandLine 含完整 --user-data-dir=<绝对路径>」的本脚本浏览器进程；
 * - Node < 22（无全局 WebSocket）在 Cdp.connect 给出清晰错误（WebSocket 必须走 globalThis）。
 */
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const IS_WIN = process.platform === 'win32';

export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
export const rel = (p) => path.relative(REPO, p).replace(/\\/g, '/');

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

export async function waitHttp(url, timeoutMs, what) {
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

export async function findFreePort(start, count = 50) {
  for (let port = start; port < start + count; port++) {
    const v4 = await canBind('127.0.0.1', port);
    const v6 = await canBind('::1', port);
    if (v4 && v6) return port;
  }
  throw new Error(`从 ${start} 起 ${count} 个端口都不空闲`);
}

export function findBrowser() {
  const candidates = (IS_WIN ? [
    process.env.E2E_BROWSER,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ] : process.platform === 'darwin' ? [
    process.env.E2E_BROWSER,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
  ] : [
    process.env.E2E_BROWSER,
    'google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser',
  ]).filter(Boolean);
  for (const file of candidates) {
    if (file.includes('/') || file.includes('\\')) {
      if (fs.existsSync(file)) return file;
    } else if (spawnSync('which', [file], { encoding: 'utf8' }).status === 0) {
      return file;
    }
  }
  throw new Error('找不到 Chrome / Edge（可用 E2E_BROWSER 指定浏览器路径）');
}

export function isExited(proc) {
  return !proc || proc.exitCode !== null || proc.signalCode !== null || proc.__exited === true;
}

export async function waitExited(proc, waitMs = 5000) {
  for (let i = 0; i < waitMs / 250 && !isExited(proc); i++) await sleep(250);
  return isExited(proc);
}

/**
 * 等浏览器退出：`isExited(chrome)` 为真，或（Windows）按 profile 精确扫描到
 * 剩余进程为 0 时提前返回——防止 Windows 上 Chrome 多进程继承句柄、主进程已退
 * 但 spawned handle 的 exit 状态迟迟不反映导致空等（实测 30s）。扫描每 1.5s 一次
 * （powershell 起进程有开销）；扫描报错或未执行（非 Windows）不算退出，继续等。
 */
async function waitExitedOrGone(chrome, profileDir, waitMs = 10000, exeNames = null) {
  const t0 = Date.now();
  let lastScan = 0;
  for (;;) {
    if (isExited(chrome)) return true;
    if (IS_WIN && Date.now() - lastScan >= 1500) {
      lastScan = Date.now();
      const scan = chromeProcessesByProfile(profileDir, exeNames);
      if (!scan.error && !scan.skipped && scan.pids.length === 0) return true;
    }
    if (Date.now() - t0 >= waitMs) return false;
    await sleep(250);
  }
}

/** 启动 vite（仓库根配置、root=仓库根）；端口由调用方用 findFreePort 选。 */
export function startVite(port) {
  const proc = spawn(
    process.execPath,
    [path.join(REPO, 'node_modules', 'vite', 'bin', 'vite.js'),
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

/** 启动无头 Chrome（WebGPU 开关与独占 profile 同 diag-roundtrip/smoke-lib-consumer）。 */
export function launchChrome(port, profileDir, browser) {
  const proc = spawn(browser, [
    '--headless=new',
    '--enable-unsafe-webgpu',
    '--no-sandbox',
    '--disable-gpu-sandbox',
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profileDir}`,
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

// ── 安全清理：只杀本套件启动的 Chrome（按完整 --user-data-dir 绝对路径精确匹配）──

const DEFAULT_EXE_NAMES = ['chrome.exe', 'msedge.exe'];

function chromeProcessesByProfile(profileDir, exeNames) {
  if (!profileDir) return { pids: [], error: null, skipped: true };
  if (!IS_WIN) return { pids: [], error: null, skipped: true };
  // 进程名取实际启动的浏览器可执行文件名（E2E_BROWSER 可指向 brave / chromium 等）：
  // 硬编码 chrome/msedge 时换浏览器后扫描恒为 0，「扫描为 0 = 已退出」会假真。
  // 未传 exeNames 时退回 DEFAULT_EXE_NAMES；单引号按 PowerShell 字面量双写转义。
  const raw = Array.isArray(exeNames) && exeNames.length > 0 ? exeNames : DEFAULT_EXE_NAMES;
  const names = [...new Set(raw.map((n) => path.basename(String(n)).replace(/'/g, "''")))];
  const nameFilter = names.map((n) => `Name='${n}'`).join(' OR ');
  const needle = '--user-data-dir=' + String(profileDir).replace(/'/g, "''");
  const script =
    `Get-CimInstance Win32_Process -Filter "${nameFilter}" | ` +
    `Where-Object { $_.CommandLine -and $_.CommandLine.Contains('${needle}') } | ForEach-Object { $_.ProcessId }`;
  const res = spawnSync('powershell', ['-NoProfile', '-NonInteractive', '-Command', script],
    { encoding: 'utf8', timeout: 60000, windowsHide: true });
  const text = `${res.stdout || ''}\n${res.stderr || ''}`;
  const pids = text.split(/\r?\n/).map((s) => s.trim()).filter((s) => /^\d+$/.test(s)).map(Number);
  return { pids, error: res.status === 0 ? null : `powershell 退出码 ${res.status}：${text.slice(0, 300)}` };
}

export async function closeBrowser(cdp, chrome, profileDir, browser = null) {
  const out = { chromeExited: false, chromeProcessesRemaining: null, killErrors: [], processScanSkipped: false, skipped: false, note: null };
  // 早退护栏：浏览器没启动（或 profile 目录未知）时直接返回——
  // 否则进程扫描的匹配串会退化成空路径，误杀机器上用户自己的 Chrome/Edge。
  if (!chrome || !profileDir) {
    out.skipped = true;
    out.processScanSkipped = true;
    out.chromeExited = true;
    return out;
  }
  // 扫描按实际启动的浏览器可执行文件名（browser 为 findBrowser() 的返回值）；
  // 传 null 时 chromeProcessesByProfile 退回 chrome/msedge 缺省列表。
  const exeNames = browser ? [path.basename(String(browser))] : null;
  if (cdp && !cdp.closed) {
    await Promise.race([cdp.send('Page.navigate', { url: 'about:blank' }), sleep(3000)]).catch(() => {});
    await Promise.race([cdp.send('Browser.close'), sleep(8000)]).catch(() => {});
  }
  // 等退出：除 child 'exit' 状态外，也按 profile 扫描短路（见 waitExitedOrGone）；
  // 上限从 30s 降到 10s——真没退就走下面的强杀 + 扫描循环兜底。
  if (!(await waitExitedOrGone(chrome, profileDir, 10000, exeNames))) {
    if (IS_WIN) spawn('taskkill', ['/pid', String(chrome.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true });
    else chrome.kill('SIGKILL');
    await waitExited(chrome, 10000);
  }
  let found = { pids: [], error: null };
  for (let round = 0; round < 20; round++) {
    found = chromeProcessesByProfile(profileDir, exeNames);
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
  found = chromeProcessesByProfile(profileDir, exeNames);
  if (found.error) out.killErrors.push(found.error);
  // 最终判定以「按完整 --user-data-dir 精确扫描的剩余进程数」为准：扫描真正执行
  // 且剩余为 0，即说明本浏览器进程已不存在。isExited(chrome) 依赖 spawned handle
  // 的 exit 状态，Windows 上可能滞后/不反映（实测 Chrome 实际已退仍为 false）——
  // 不能单独作为失败判据。非 Windows 无进程扫描能力，维持 isExited 单独判定。
  const handleExited = isExited(chrome);
  const scanClean = IS_WIN && !found.error && !found.skipped && found.pids.length === 0;
  out.chromeExited = handleExited || scanClean;
  if (!handleExited && scanClean) {
    out.note = 'child handle exit 状态未反映，但按 profile 扫描剩余进程为 0 → 判定已退出';
  }
  out.chromeProcessesRemaining = IS_WIN ? found.pids.length : null;
  out.processScanSkipped = !IS_WIN;
  return out;
}

// ── 极简 CDP 客户端（与 diag-roundtrip.mjs / smoke-lib-consumer.mjs 同一套）────

export class Cdp {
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
      // Node 22 起才有全局 WebSocket；老 Node 上显式报清晰错（ESLint no-undef 认 globalThis 形式）。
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

// ── 页面求值工具 ─────────────────────────────────────────────────────────────

export async function evaluate(cdp, expression) {
  const res = await cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (res.exceptionDetails) {
    const d = res.exceptionDetails;
    throw new Error(`页面求值异常：${(d.exception && d.exception.description) || d.text}`);
  }
  return res.result.value;
}

export async function waitFor(cdp, timeoutMs, expr, what) {
  const t0 = Date.now();
  let last = null;
  for (;;) {
    last = await evaluate(cdp, `!!(${expr})`).catch((e) => `求值抛错：${e.message}`);
    if (last === true) return;
    if (Date.now() - t0 >= timeoutMs) break;
    await sleep(250);
  }
  throw new Error(`等 ${what} 超时（${timeoutMs} ms），最后取值：${JSON.stringify(last).slice(0, 600)}`);
}

/** 导航到 url 并等 location.href 真的变成它（无头 Chrome 偶发导航静默落空，失败就重发）。 */
export async function navTo(cdp, url) {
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

/**
 * 等示例页启动收尾：__DEMO_OK 已置（true/false）或 __errors 已非空（出错早退）。
 * 返回页面 harness 协议快照（DemoUtils：window.__DEMO_OK / __ready / __errors / window.viewer）。
 */
export async function waitDemoPage(cdp, timeoutMs = 90000) {
  await waitFor(cdp, timeoutMs,
    '(window.__DEMO_OK !== undefined) || (Array.isArray(window.__errors) && window.__errors.length > 0)',
    '示例页启动完成（__DEMO_OK / __errors）');
  return evaluate(cdp, `({
    demoOk: window.__DEMO_OK === undefined ? null : window.__DEMO_OK,
    ready: window.__ready === undefined ? null : window.__ready,
    errors: Array.isArray(window.__errors) ? window.__errors.slice() : [],
    hasViewer: !!window.viewer,
  })`);
}

/**
 * 清理是否干净。判据（见 closeBrowser 的结算逻辑）：
 * - chromeExited：由 closeBrowser 结算 = isExited(chrome) ||（Windows 按实际启动
 *   的浏览器进程名 + 完整 profile 路径精确扫描剩余进程为 0）。spawned handle 的 exit 事件/状态在
 *   Windows 上可能滞后不反映（实测 Chrome 已退仍为 false），故扫描为 0 即
 *   判定已退出；不要改回只看 isExited（会误报「清理不干净」）。
 * - processScanSkipped || chromeProcessesRemaining === 0：非 Windows 无扫描能力
 *   时放行；Windows 必须扫描剩余 0。
 * - viteExited / profileRemoved / killErrors 为空：同样为硬要求。
 */
export function cleanupIsClean(c) {
  return c.chromeExited === true
    && (c.processScanSkipped === true || c.chromeProcessesRemaining === 0)
    && c.viteExited === true
    && c.profileRemoved === true
    && Array.isArray(c.killErrors) && c.killErrors.length === 0;
}

/**
 * 起主题会话：vite（仓库根配置）→ 等示例页 200 → 无头 Chrome（独占 profile）→ 连 CDP →
 * 导航到 pagePath → 调 fn(session)。收尾必做：安全关浏览器、杀 vite、落调试日志、
 * 删 profile；成功且清理干净时删整个 workDir，失败则保留 workDir 复现目录。
 * @returns {Promise<{ result: any, error: Error|null, cleanup: object }>}
 */
export async function withPageSession(ctx, { name, pagePath }, fn) {
  const workDir = path.join(ctx.runDir, name);
  fs.mkdirSync(workDir, { recursive: true });
  const env = { vite: null, chrome: null, cdp: null, profile: null, browser: null };
  let result = null;
  let error = null;
  let cleanup = null;
  try {
    const port = await findFreePort(5250 + (process.pid % 100) * 5);
    env.vite = startVite(port);
    const baseUrl = `http://127.0.0.1:${port}`;
    const pageUrl = baseUrl + pagePath;
    await waitHttp(pageUrl, 60000, `vite 示例页 ${pagePath}`);
    const browser = findBrowser();
    env.browser = browser;
    const debugPort = await findFreePort(9400 + (process.pid % 500));
    env.profile = path.join(workDir, `profile-${name}-${process.pid}`);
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
      cdpErrors.push(String(((d.exception && (d.exception.description || d.exception.className)) || d.text || '')).slice(0, 500));
    });
    await env.cdp.send('Runtime.enable');
    await env.cdp.send('Page.enable');
    await navTo(env.cdp, pageUrl);
    result = await fn({ cdp: env.cdp, baseUrl, pageUrl, cdpErrors, vite: env.vite, chrome: env.chrome });
  } catch (e) {
    error = e;
  } finally {
    const closed = await closeBrowser(env.cdp, env.chrome, env.profile, env.browser)
      .catch((e) => ({ chromeExited: false, chromeProcessesRemaining: null, killErrors: [String(e)], processScanSkipped: true, note: null }));
    if (env.vite && !isExited(env.vite)) {
      env.vite.kill();
      await waitExited(env.vite, 5000);
    }
    try {
      if (env.vite && env.vite.getLog) fs.writeFileSync(path.join(workDir, 'vite.log'), String(env.vite.getLog()).slice(-8000));
      if (env.chrome && env.chrome.getStderr) fs.writeFileSync(path.join(workDir, 'chrome.log'), String(env.chrome.getStderr()).slice(-8000));
      if (error) fs.writeFileSync(path.join(workDir, 'error.txt'), String((error && error.stack) || error));
    } catch (writeErr) {
      ctx.log(`[${name}] 写调试日志失败：${(writeErr && writeErr.message) || writeErr}`);
    }
    if (env.profile) {
      for (let i = 0; i < 60; i++) {
        try { fs.rmSync(env.profile, { recursive: true, force: true }); break; }
        catch { await sleep(500); }
      }
    }
    cleanup = {
      chromeExited: closed.chromeExited,
      chromeProcessesRemaining: closed.chromeProcessesRemaining,
      processScanSkipped: closed.processScanSkipped === true,
      killErrors: closed.killErrors,
      note: closed.note ?? null,
      viteExited: !env.vite || isExited(env.vite),
      profileRemoved: !env.profile || !fs.existsSync(env.profile),
      workDir: rel(workDir),
      workDirRemoved: false,
    };
    if (!error && cleanupIsClean(cleanup)) {
      try {
        fs.rmSync(workDir, { recursive: true, force: true });
        cleanup.workDirRemoved = !fs.existsSync(workDir);
      } catch (rmErr) {
        cleanup.workDirRemoved = false;
        cleanup.workDirRemoveError = String((rmErr && rmErr.message) || rmErr);
      }
    }
  }
  return { result, error, cleanup };
}

/** 把 withPageSession 返回的 { result, error, cleanup } 折成场景协议 { ok, error, details }。 */
export function sessionOutcome(result, error, cleanup) {
  if (error) {
    return { ok: false, error: String((error && error.stack) || error), details: { cleanup } };
  }
  const out = result || {};
  const details = { ...(out.details || {}), cleanup };
  if (out.ok !== true) {
    return { ok: false, error: out.error || '检查失败', details };
  }
  if (!cleanupIsClean(cleanup)) {
    return { ok: false, error: `清理不干净：${JSON.stringify(cleanup)}`, details };
  }
  return { ok: true, error: null, details };
}

/**
 * 跑仓库内一个 node 脚本（子进程），收集 stdout/stderr 并带超时（超时 kill）。
 * @returns {Promise<{ exitCode: number|null, signal: string|null, timedOut: boolean, durationMs: number, stdout: string, stderr: string }>}
 */
export function runChildScript(scriptRelPath, { args = [], timeoutMs = 600000 } = {}) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const proc = spawn(process.execPath, [path.join(REPO, scriptRelPath), ...args],
      { cwd: REPO, env: { ...process.env }, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    let stdout = '';
    let stderr = '';
    let timedOut = false;
    let done = false;
    proc.stdout.on('data', (d) => { stdout += d; });
    proc.stderr.on('data', (d) => { stderr += d; });
    const timer = setTimeout(() => {
      timedOut = true;
      try { proc.kill(); }
      catch (e) { stderr += `\n[e2e] kill 超时子进程失败：${(e && e.message) || e}`; }
    }, timeoutMs);
    const finish = (code, signal) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      resolve({ exitCode: code === undefined ? null : code, signal: signal || null, timedOut, durationMs: Date.now() - t0, stdout, stderr });
    };
    proc.on('error', (err) => { stderr += `\n[e2e] spawn error: ${(err && err.message) || err}`; finish(null, null); });
    proc.on('close', (code, signal) => finish(code, signal));
  });
}

/** 读本次运行新写出的结果 JSON（mtime 早于本次启动 1 s 以上的旧文件判为「旧结果」）。 */
export function readFreshJson(file, startedAtMs) {
  if (!fs.existsSync(file)) return { json: null, error: `结果文件不存在：${rel(file)}` };
  const st = fs.statSync(file);
  if (st.mtimeMs < startedAtMs - 1000) {
    return { json: null, error: `结果文件是旧结果（mtime ${new Date(st.mtimeMs).toISOString()} < 本次启动 ${new Date(startedAtMs).toISOString()}）：${rel(file)}` };
  }
  try {
    return { json: JSON.parse(fs.readFileSync(file, 'utf8')), error: null };
  } catch (e) {
    return { json: null, error: `结果文件不是合法 JSON：${(e && e.message) || e}` };
  }
}

