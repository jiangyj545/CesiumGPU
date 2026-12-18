/**
 * session.mjs — bench 单场景会话：临时 vite 工程（root = scripts/bench/pages）→ 无头 Chrome → CDP →
 * `fn(session)` → 权威清理。骨架与 scripts/e2e/harness.mjs 同一套，清理判据 / CDP 客户端 / 求值工具
 * 直接 import 复用，不复制安全扫描逻辑；只自写两处薄壳：`startBenchVite`（带 --config，照
 * scripts/diag-roundtrip.mjs）与 `launchBenchChrome`（harness launchChrome 同款 flags +
 * `--force-device-scale-factor=1`、`--window-size=1280,720`）。
 *
 * 页面托管契约（给 scenes 工人）：
 *   - 页面文件放 `scripts/bench/pages/<scene>.html`，URL 为 `/<scene>.html`；
 *   - 页内 `import * as engine from '/@fs/<REPO>/src/index.ts'`（fs.allow 含 REPO）；
 *   - `public/` 目录按仓库根 `public/` 托管（`/data/...`、`/images/...`）；
 *   - `/fixtures/<path>` → `<runDir>/fixtures/<path>`（fixtures.mjs 的 fixturesRoot(runDir)），
 *     依次回退 `<runDir>/public/fixtures/<path>`、`.omc/tmp/bench/fixtures/<path>`；
 *   - 别依赖固定就绪协议：场景自己在 `run(ctx)` 里用 `session.waitFor` 等页面自己的变量。
 *
 * 会话结束（fn 返回后、关浏览器前）顺带探一次环境（浏览器版本 / adapter.info / 视口）供 run.mjs
 * 组装 `env.gpuFingerprint`；run.mjs 用 `getSessionEnv()` 读取。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {
  REPO, sleep, rel, findFreePort, findBrowser, waitHttp, closeBrowser, cleanupIsClean,
  Cdp, evaluate as evaluateBase, waitFor as waitForBase, navTo as navToBase,
  isExited, waitExited, sessionOutcome,
} from '../../e2e/harness.mjs';

export {
  REPO, rel, sleep, cleanupIsClean, sessionOutcome, Cdp,
  evaluateBase as evaluate, waitForBase as waitFor, navToBase as navTo,
  findFreePort, findBrowser, waitHttp, isExited, waitExited,
};

export const FIXTURES_DIR = path.join(REPO, '.omc', 'tmp', 'bench', 'fixtures');
export const PAGES_DIR = path.join(REPO, 'scripts', 'bench', 'pages');
export const VITE_CACHE_DIR = path.join(REPO, '.omc', 'tmp', 'bench', '.vite-cache');
export const DEFAULT_VIEWPORT = Object.freeze({ width: 1280, height: 720 });

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.map': 'application/json',
  '.gltf': 'model/gltf+json', '.glb': 'model/gltf-binary', '.b3dm': 'application/octet-stream',
  '.pnts': 'application/octet-stream', '.i3dm': 'application/octet-stream', '.cmpt': 'application/octet-stream',
  '.bin': 'application/octet-stream', '.ply': 'application/octet-stream', '.spz': 'application/octet-stream',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm', '.txt': 'text/plain; charset=utf-8', '.wgsl': 'text/plain; charset=utf-8',
};

export function mimeTypeFor(file) {
  return MIME[path.extname(String(file)).toLowerCase()] ?? 'application/octet-stream';
}

// ── Chrome 受限端口（Chrome 拒绝连接 → chrome-error://chromewebdata，导航静默失败）──────────
// 清单取 Chromium `net::IsPortReserved`/kRestrictedPorts 的常见项；vite 端口范围 5600–6095 会抽到 6000，
// 调试端口范围 9900–10399 会抽到 10080，二者都必须跳过。
const CHROME_UNSAFE_PORTS = new Set([
  1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95, 101, 102, 103, 104, 109, 110,
  111, 113, 115, 117, 119, 123, 135, 137, 139, 143, 161, 179, 389, 427, 465, 512, 513, 514, 515, 526, 530, 531, 532,
  540, 548, 554, 556, 563, 587, 601, 636, 989, 990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045, 5060, 5061,
  6000, 6566, 6697, 10080,
]);

/** 端口是否被 Chrome 视为不安全（拒绝连接）；非法端口也视为不安全。 */
export function isChromeUnsafePort(port) {
  if (!Number.isInteger(port) || port <= 0 || port > 65535) return true;
  if (port >= 6665 && port <= 6669) return true; // IRC 连续段
  return CHROME_UNSAFE_PORTS.has(port);
}

/** >= start 的第一个 Chrome 允许端口。 */
export function nextSafePort(start) {
  let p = Number.isInteger(start) && start > 0 ? start : 1;
  while (isChromeUnsafePort(p) && p <= 65535) p++;
  return p;
}

/**
 * 在 [start, start + span) 内找一个「Chrome 允许且真正空闲」的端口（先跳受限端口，再用 harness 的
 * findFreePort 探测空闲）；段内找不到再放宽到 start 之后 5000 个候选。找不到抛错。
 */
export async function findFreePortAvoidingUnsafe(start, span = 500) {
  const base = nextSafePort(start);
  const limit = start + Math.max(1, span);
  for (let p = base; p < limit; p = nextSafePort(p + 1)) {
    try {
      return await findFreePort(p, 1);
    } catch {
      // 被占用：继续下一个
    }
  }
  for (let p = base; p < start + 5000 && p <= 65535; p = nextSafePort(p + 1)) {
    try {
      return await findFreePort(p, 1);
    } catch {
      // 被占用：继续下一个
    }
  }
  throw new Error(`从 ${start} 起找不到可用且 Chrome 允许的端口`);
}

let sessionSeq = 0;
let envProbe = null;

/** 本轮 run 里探到的环境（首个有 adapter 的会话为准）；无会话时为 null。 */
export function getSessionEnv() {
  return envProbe;
}

export function resetSessionEnv() {
  envProbe = null;
}

function mergeEnvProbe(out) {
  if (!out) return;
  if (!envProbe) envProbe = { browser: null, browserMajor: null, browserPath: null, adapter: null, viewport: null, viewportOverride: null };
  if (out.browser && !envProbe.browser) envProbe.browser = out.browser;
  if (Number.isInteger(out.browserMajor) && !Number.isInteger(envProbe.browserMajor)) envProbe.browserMajor = out.browserMajor;
  if (out.browserPath && !envProbe.browserPath) envProbe.browserPath = out.browserPath;
  if (out.adapter && !envProbe.adapter) envProbe.adapter = out.adapter;
  if (out.viewport) envProbe.viewport = out.viewport;
  // 视口 override：任一会话失败即为 false（如实记录），否则记首次成功值
  if (out.viewportOverride === false) envProbe.viewportOverride = false;
  else if (typeof out.viewportOverride === 'boolean' && envProbe.viewportOverride == null) envProbe.viewportOverride = out.viewportOverride;
}

/** 启动 vite（自定义配置文件；root = scripts/bench/pages）。端口由调用方用 findFreePort 选。 */
export function startBenchVite({ port, configPath }) {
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

/**
 * bench 专用 Chrome 启动参数（纯函数，便于单测）：harness.launchChrome 同款 flags + dpr=1 + 视口窗口 +
 * 帧率/VSync 解除（H1：无头 rAF 原被 ~164 fps 节拍卡住，frame 中位恒 6.1 ms 无分辨力）+ 关后台节流。
 */
export function benchChromeArgs({ port, profileDir, viewport = DEFAULT_VIEWPORT } = {}) {
  const width = Number(viewport?.width) || DEFAULT_VIEWPORT.width;
  const height = Number(viewport?.height) || DEFAULT_VIEWPORT.height;
  return [
    '--headless=new',
    '--enable-unsafe-webgpu',
    '--no-sandbox',
    '--disable-gpu-sandbox',
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profileDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--force-device-scale-factor=1',
    `--window-size=${width},${height}`,
    // 帧率 / VSync / 后台节流全部解除：rAF 尽可能贴 GPU/CPU 真实耗时出帧（仍受无头合成器节拍影响，
    // 故报告口径以 gpu.medianMs / cpu.medianMs 为主指标，frame 仅作 rAF 间隔参考）
    '--disable-frame-rate-limit',
    '--disable-gpu-vsync',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    'about:blank',
  ];
}

/** 启动无头 Chrome：参数见 {@link benchChromeArgs}。 */
export function launchBenchChrome({ port, profileDir, browser, viewport = DEFAULT_VIEWPORT }) {
  const proc = spawn(browser, benchChromeArgs({ port, profileDir, viewport }),
    { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let stderr = '';
  proc.stderr.on('data', (d) => { stderr += d; });
  proc.on('exit', () => { proc.__exited = true; });
  proc.getStderr = () => stderr;
  return proc;
}

/**
 * 会话结束后是否删除场景工作目录（`<runDir>/<scene>/`）：无错误 + 清理干净 + 未 `--keep` 才删；
 * 失败目录（vite.log / chrome.log / error.txt）始终保留供复现。纯函数，便于单测。
 */
export function shouldRemoveWorkDir({ error = null, cleanupClean = false, keep = false } = {}) {
  return !error && cleanupClean === true && keep !== true;
}

const slash = (p) => String(p).replace(/\\/g, '/');

/** 写临时 vite 配置（root = scripts/bench/pages；别名 / 预打包 / fs.allow / .wgsl loader 同 diag-roundtrip）。 */
export function writeBenchViteConfig({ configPath, runDir }) {
  const publicDir = path.join(REPO, 'public');
  const extraPublic = path.join(runDir, 'public');
  fs.mkdirSync(VITE_CACHE_DIR, { recursive: true });
  fs.writeFileSync(configPath, `import fs from 'node:fs';
import path from 'node:path';

const REPO = ${JSON.stringify(slash(REPO))};
const PAGES = ${JSON.stringify(slash(PAGES_DIR))};
const PUBLIC_DIR = ${JSON.stringify(slash(publicDir))};
const RUN_DIR = ${JSON.stringify(slash(runDir))};
const EXTRA_PUBLIC = ${JSON.stringify(slash(extraPublic))};
const FIXTURES_DIR = ${JSON.stringify(slash(FIXTURES_DIR))};
const CACHE_DIR = ${JSON.stringify(slash(VITE_CACHE_DIR))};
const MIME = ${JSON.stringify(MIME)};

function tryServe(res, root, rel, head) {
  const base = path.resolve(root);
  const file = path.resolve(base, rel);
  if (!file.startsWith(base + path.sep)) return false;
  let st;
  try { st = fs.statSync(file); } catch { return false; }
  if (!st.isFile()) return false;
  res.statusCode = 200;
  res.setHeader('Content-Type', MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream');
  res.setHeader('Content-Length', String(st.size));
  if (head) { res.end(); return true; }
  fs.createReadStream(file).pipe(res);
  return true;
}

function benchStatic(fixtureRoots, extraPublic) {
  return (req, res, next) => {
    if (req.method !== 'GET' && req.method !== 'HEAD') return next();
    const url = req.url ?? '/';
    if (url.startsWith('/@') || url.startsWith('/node_modules/') || url.startsWith('/__vite')) return next();
    let pathname;
    try { pathname = decodeURIComponent(url.split('?')[0].split('#')[0]); } catch { return next(); }
    if (pathname.endsWith('/')) return next();
    const head = req.method === 'HEAD';
    try {
      if (pathname.startsWith('/fixtures/')) {
        const rel = pathname.slice('/fixtures/'.length);
        for (const root of fixtureRoots) if (tryServe(res, root, rel, head)) return;
      }
      if (extraPublic && tryServe(res, extraPublic, pathname.slice(1), head)) return;
    } catch (err) {
      res.statusCode = 500;
      res.end(String((err && err.message) || err));
      return;
    }
    next();
  };
}

export default {
  root: PAGES,
  appType: 'mpa',
  logLevel: 'warn',
  publicDir: PUBLIC_DIR,
  cacheDir: CACHE_DIR,
  resolve: {
    alias: {
      draco3dgltf: ${JSON.stringify(slash(path.join(REPO, 'node_modules', 'draco3dgltf')))},
      // 页面可直接 import * as engine from '@engine' / from '@engine-src/splats/SplatData.ts'
      '@engine': ${JSON.stringify(slash(path.join(REPO, 'src', 'index.ts')))},
      '@engine-src': ${JSON.stringify(slash(path.join(REPO, 'src')))},
    },
  },
  // draco3dgltf 解码胶水是 CJS：非仓库根下 noDiscovery 不会自动预打包，必须显式 include
  //（冷缓存下 vite 以 /@fs 直接提供 CJS，Chrome 报 "does not provide an export named 'default'"）。
  optimizeDeps: { noDiscovery: true, include: ['draco3dgltf/draco_decoder_gltf_nodejs.js'] },
  server: {
    host: '127.0.0.1', strictPort: true,
    fs: { strict: false, allow: [REPO, PAGES] },
    watch: { ignored: ['**/profile-*/**', '**/.vite-cache/**'] },
  },
  plugins: [
    { name: 'bench-fixtures', configureServer(server) { server.middlewares.use(benchStatic([path.join(RUN_DIR, 'fixtures'), path.join(EXTRA_PUBLIC, 'fixtures'), FIXTURES_DIR], EXTRA_PUBLIC)); } },
    { name: 'wgsl-loader', transform(src, id) {
      if (id.endsWith('.wgsl')) return { code: 'export default ' + JSON.stringify(src) + ';', map: null };
      return undefined;
    } },
  ],
};
`);
}

// ── 环境探针（浏览器版本 / adapter.info / 视口）────────────────────────────

const ADAPTER_PROBE = `(async () => {
  if (typeof navigator === 'undefined' || !navigator.gpu || typeof navigator.gpu.requestAdapter !== 'function') return null;
  try {
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!a) return null;
    let info = (a.info && typeof a.info === 'object') ? a.info : {};
    if (!info.vendor && typeof a.requestAdapterInfo === 'function') { try { info = (await a.requestAdapterInfo()) || info; } catch (e) {} }
    let features = [];
    try { features = Array.from(a.features || []); } catch (e) { try { a.features.forEach((f) => features.push(f)); } catch (e2) {} }
    const lim = a.limits || {};
    const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
    const str = (v) => (typeof v === 'string' && v ? v : null);
    const hasTs = !!(a.features && typeof a.features.has === 'function' && a.features.has('timestamp-query'))
      || features.indexOf('timestamp-query') >= 0;
    return {
      vendor: str(info.vendor), architecture: str(info.architecture), device: str(info.device), description: str(info.description),
      timestampQuery: hasTs,
      maxStorageBufferBindingSize: num(lim.maxStorageBufferBindingSize), maxTextureDimension2D: num(lim.maxTextureDimension2D),
    };
  } catch (e) { return null; }
})()`;

const VIEWPORT_PROBE = `(() => {
  const c = document.querySelector('canvas');
  const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
  return {
    width: num(window.innerWidth), height: num(window.innerHeight), dpr: num(window.devicePixelRatio),
    canvasWidth: c ? num(c.width) : null, canvasHeight: c ? num(c.height) : null,
  };
})()`;

function browserMajorOf(product) {
  const m = /(?:Chrome|Chromium|Edg|HeadlessChrome)\/(\d+)/.exec(String(product ?? ''));
  return m ? Number(m[1]) : null;
}

/**
 * 在已导航到 bench 页面的会话里探环境；任何一步失败都只记 null，不影响场景结果。
 * `skipPage=true`（页面 JS 可能已坏 / 正忙）时只探浏览器版本，不碰页面求值。
 */
export async function probeSessionEnv(cdp, { browser = null, viewport = DEFAULT_VIEWPORT, viewportOverride = null, skipPage = false } = {}) {
  const out = {
    browser: null, browserMajor: null, browserPath: browser, adapter: null, viewport: null,
    viewportOverride: typeof viewportOverride === 'boolean' ? viewportOverride : null,
  };
  try {
    const ver = await cdp.send('Browser.getVersion');
    if (ver && typeof ver.product === 'string') {
      out.browser = ver.product;
      out.browserMajor = browserMajorOf(ver.product);
    }
  } catch { /* 探针失败：环境记 null（下面 mergeEnvProbe 只取有值字段） */ }
  if (skipPage) return out;
  try {
    const vp = await evaluateBase(cdp, VIEWPORT_PROBE);
    if (vp && typeof vp === 'object') {
      out.viewport = {
        width: Number.isFinite(vp.width) ? vp.width : viewport.width,
        height: Number.isFinite(vp.height) ? vp.height : viewport.height,
        dpr: Number.isFinite(vp.dpr) && vp.dpr > 0 ? vp.dpr : 1,
        canvasWidth: Number.isFinite(vp.canvasWidth) ? vp.canvasWidth : null,
        canvasHeight: Number.isFinite(vp.canvasHeight) ? vp.canvasHeight : null,
      };
    }
  } catch { /* 页面可能已被场景改写：视口留 null */ }
  try {
    const adapter = await evaluateBase(cdp, ADAPTER_PROBE);
    if (adapter && typeof adapter === 'object') out.adapter = adapter;
  } catch { /* 无 WebGPU：adapter 留 null（run.mjs 据此不做机器匹配） */ }
  return out;
}

function bindEvaluate(cdp) {
  return (...args) => (args.length >= 2 ? evaluateBase(args[0], args[1]) : evaluateBase(cdp, args[0]));
}

function bindWaitFor(cdp) {
  return (...args) => (typeof args[0] === 'number' ? waitForBase(cdp, ...args) : waitForBase(...args));
}

/**
 * 起一个 bench 会话：vite → 等页面 200 → 无头 Chrome（独占 profile）→ 连 CDP → 导航 pagePath →
 * 调 `fn(session)` → 探环境 → 关浏览器 / 杀 vite / 落日志 / 删 profile；成功且清理干净且未 `--keep`
 * 时删整个 workDir，失败保留复现目录。
 *
 * @param ctx run.mjs 的场景上下文（用 ctx.runDir / ctx.log / ctx.args.keep）
 * @param {{ name: string, pagePath: string, viewport?: { width: number, height: number } }} opts
 *   pagePath 相对页面根（`/city-tiles.html` 或 `city-tiles.html`，可带 query）
 * @param {(session: object) => Promise<any>} fn
 * @returns {Promise<{ result: any, error: Error|null, cleanup: object, cdpErrors: string[] }>}
 *   session = { cdp, pageUrl, baseUrl, evaluate, waitFor, navTo, sleep, cdpErrors, log, viewport, viewportOverride }
 *   导航前经 CDP `Emulation.setDeviceMetricsOverride` 强制视口 1280×720 / dpr 1；失败或实测不符时
 *   `viewportOverride=false`（env.viewport 记实测值，指纹随之用实测宽高）。
 */
export async function withBenchSession(ctx, { name, pagePath, viewport = DEFAULT_VIEWPORT }, fn) {
  if (typeof fn !== 'function') throw new TypeError('withBenchSession: fn 必须是函数');
  if (!ctx || typeof ctx.runDir !== 'string' || !ctx.runDir) throw new TypeError('withBenchSession: ctx.runDir 缺失');
  if (typeof pagePath !== 'string' || !pagePath.trim()) throw new TypeError('withBenchSession: pagePath 缺失');
  if (!fs.existsSync(PAGES_DIR)) {
    throw new Error(`bench 页面根目录不存在：${rel(PAGES_DIR)}（场景页应放 scripts/bench/pages/<scene>.html）`);
  }
  const workDir = path.join(ctx.runDir, name);
  fs.mkdirSync(workDir, { recursive: true });
  const env = { vite: null, chrome: null, cdp: null, profile: null, browser: null };
  const cdpErrors = [];
  const log = (line) => { if (typeof ctx.log === 'function') ctx.log(line); };
  let result = null;
  let error = null;
  let cleanup = null;
  // 声明提到 try 外：catch 分支的 probeSessionEnv 兜底也要用它（原先声明在 try 内，
  // 一旦 try 内抛错，catch 引用未定义变量 → ReferenceError 掩盖真实错误，2026-12-19 实测）。
  let viewportOverride = false;
  try {
    const configPath = path.join(workDir, 'vite.config.mjs');
    writeBenchViteConfig({ configPath, runDir: ctx.runDir });
    const port = await findFreePortAvoidingUnsafe(5600 + (process.pid % 100) * 5, 200);
    env.vite = startBenchVite({ port, configPath });
    const baseUrl = `http://127.0.0.1:${port}`;
    // 页面根 = scripts/bench/pages：`/city-tiles.html`（也容忍 `/pages/city-tiles.html` 写法）；query 原样透传
    const normalizedPath = pagePath.startsWith('/pages/') ? pagePath.slice('/pages'.length) : pagePath;
    const pageUrl = baseUrl + (normalizedPath.startsWith('/') ? normalizedPath : `/${normalizedPath}`);
    await waitHttp(pageUrl, 60000, `vite bench 页面 ${pagePath}`);
    env.browser = findBrowser();
    const debugPort = await findFreePortAvoidingUnsafe(9900 + (process.pid % 500), 300);
    env.profile = path.join(workDir, `profile-${name}-${process.pid}-${++sessionSeq}`);
    fs.mkdirSync(env.profile, { recursive: true });
    env.chrome = launchBenchChrome({ port: debugPort, profileDir: env.profile, browser: env.browser, viewport });
    await waitHttp(`http://127.0.0.1:${debugPort}/json/version`, 40000, 'Chrome 远程调试端口');
    const list = await waitHttp(`http://127.0.0.1:${debugPort}/json/list`, 10000, 'Chrome 页面列表');
    const page = (list.json || []).find((t) => t.type === 'page');
    if (!page) throw new Error('Chrome 没有 page 目标');
    env.cdp = await Cdp.connect(page.webSocketDebuggerUrl);
    env.cdp.on('Runtime.exceptionThrown', (p) => {
      const d = p.exceptionDetails || {};
      cdpErrors.push(String(((d.exception && (d.exception.description || d.exception.className)) || d.text || '')).slice(0, 500));
    });
    await env.cdp.send('Runtime.enable');
    await env.cdp.send('Page.enable');
    // 强制视口 1280×720（dpr 1）：`--window-size` 只给外框，无头实际内尺寸曾是 1264×569，
    // 会把机器指纹写成 ...-1264x569。override 失败或实测不符 → viewportOverride=false，按实测值记录。
    const wantW = Number(viewport?.width) || DEFAULT_VIEWPORT.width;
    const wantH = Number(viewport?.height) || DEFAULT_VIEWPORT.height;
    try {
      await env.cdp.send('Emulation.setDeviceMetricsOverride', { width: wantW, height: wantH, deviceScaleFactor: 1, mobile: false });
      viewportOverride = true;
    } catch (e) {
      log(`[${name}] Emulation.setDeviceMetricsOverride 失败（按实测视口继续）：${(e && e.message) || e}`);
    }
    await navToBase(env.cdp, pageUrl);
    if (viewportOverride) {
      try {
        const measured = await evaluateBase(env.cdp, '({ w: window.innerWidth, h: window.innerHeight, dpr: window.devicePixelRatio })');
        if (!measured || measured.w !== wantW || measured.h !== wantH) {
          viewportOverride = false;
          log(`[${name}] 视口 override 后实测 ${measured ? `${measured.w}x${measured.h}` : 'n/a'} ≠ ${wantW}x${wantH}，按实测值记录`);
        }
      } catch (e) {
        viewportOverride = false;
        log(`[${name}] 视口实测失败（按默认值记录）：${(e && e.message) || e}`);
      }
    }
    const session = {
      cdp: env.cdp,
      pageUrl,
      baseUrl,
      viewport: { ...DEFAULT_VIEWPORT, ...(viewport || {}) },
      viewportOverride,
      cdpErrors,
      evaluate: bindEvaluate(env.cdp),
      waitFor: bindWaitFor(env.cdp),
      navTo: (url) => navToBase(env.cdp, url),
      sleep,
      log,
    };
    result = await fn(session);
    mergeEnvProbe(await probeSessionEnv(env.cdp, { browser: env.browser, viewport, viewportOverride }));
  } catch (e) {
    error = e;
    // 失败路径也尽量探浏览器版本（Browser.getVersion 不依赖页面 JS；5 s 内不回就放弃），
    // 让 result.env 的 browser / 指纹在场景失败时仍有值；页面求值（视口 / adapter）跳过。
    if (env.cdp && !env.cdp.closed) {
      const out = await Promise.race([
        probeSessionEnv(env.cdp, { browser: env.browser, viewport, viewportOverride, skipPage: true }),
        sleep(5000).then(() => null),
      ]).catch(() => null);
      mergeEnvProbe(out);
    }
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
      log(`[${name}] 写调试日志失败：${(writeErr && writeErr.message) || writeErr}`);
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
    const keep = !!(ctx.args && ctx.args.keep) || ctx.keep === true;
    if (shouldRemoveWorkDir({ error, cleanupClean: cleanupIsClean(cleanup), keep })) {
      try {
        fs.rmSync(workDir, { recursive: true, force: true });
        cleanup.workDirRemoved = !fs.existsSync(workDir);
      } catch (rmErr) {
        cleanup.workDirRemoved = false;
        cleanup.workDirRemoveError = String((rmErr && rmErr.message) || rmErr);
      }
    }
  }
  return { result, error, cleanup, cdpErrors };
}
