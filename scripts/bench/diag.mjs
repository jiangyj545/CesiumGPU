#!/usr/bin/env node
/**
 * diag.mjs — 性能归因诊断入口（独立于 run.mjs / `npm run bench` / `--check`）：不改引擎与基准页面，
 * 页面 ready 后经 `Runtime.evaluate` 注入分段计时（Chain 包装 viewer.preRender / scene.render 及各子系统
 * 方法），记录逐帧各段耗时、rAF 间隔、longtask，可选 CDP Profiler 采 CPU Profile，输出「哪段在吃 CPU /
 * 尖峰帧里哪段放大」的定量表。
 *
 * 用法：node scripts/bench/diag.mjs [--scene points-1m,terrain-imagery] [--frames 600] [--warmup 120]
 *        [--profile] [--repeat 1] [--out .omc/tmp/perf-diag] [--gpu-stride n] [--keep] [--json] [--help]
 *
 * 输出：<out>/<runId>/<scene>[ -r<k>]/{frames.json, segments.json, profile.cpuprofile, summary.md}
 *       + <out>/<runId>/summary.md（+ diag.json 便于程序读取）；`--json` 时 stdout 只打最终 JSON。
 * 退出码：0 全部成功｜1 场景失败 / 注入或采集失败 / 页面或 CDP 报错 / 清理不净｜2 用法或内部异常。
 *
 * 注意：页面里 `viewer / scene / tileset` 是 `<script type="module">` 的模块作用域变量，不挂在 window 上；
 * 注入脚本通过 `import(engineUrl)`（与页面同一模块 URL → 同一模块实例）拿引擎类原型，临时包
 * `Viewer.prototype._applyInertia` / `Scene.prototype.updateDynamicEntities` / `Tileset3D.prototype.update`
 * 捕获实例，再在实例上挂分段计时。拿不到的段进「未命中」清单，绝不猜路径。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { REPO, rel, withBenchSession, cleanupIsClean, FIXTURES_DIR } from './lib/session.mjs';
import { ensurePointsFixture } from './lib/fixtures.mjs';
import { UsageError } from './lib/args.mjs';
import { EXIT } from './lib/schema.mjs';
import {
  FRAME_METRICS, aggregateProfile, frameMetricSummary, mergeSegmentMeta, renderRunSummary, renderSceneSummary,
  segmentTable, spikeBreakdown,
} from './lib/diag.mjs';

const DEFAULT_OUT = '.omc/tmp/perf-diag'; // 相对仓库根（path.resolve 处理；保持正斜杠以便日志 / 单测稳定）
const DIAG_SCHEMA = 1;

/**
 * 场景描述（页面 URL + 复刻自 scenes/<name>.mjs 的 buildPagePath 参数）。
 * 场景模块没有导出 buildPagePath / 相机常量，这里按源码复刻；改场景机位或 GPU_STRIDE 时须同步。
 */
const SCENE_SPECS = {
  'points-1m': {
    pageUrl: '/points-1m.html',
    readyTimeoutMs: 180000,
    camera: '114.4057,30.507,150,0,-89.9',
    fixture: '/fixtures/points-1m/tileset.json',
    gpuStride: 1, // 复刻 scripts/bench/scenes/points1m.mjs 的 GPU_STRIDE（第四波 W4 起为 1）
    needPointsFixture: true,
    wantTileset: true,
  },
  'terrain-imagery': {
    pageUrl: '/terrain-imagery.html',
    readyTimeoutMs: 220000,
    camera: '-107,24.1007,7500,0,-4.29',
    terrainLevel: 12,
    settleMs: 2000,
    image: '/images/world.jpg',
    needPointsFixture: false,
    wantTileset: false,
  },
};

const HELP_TEXT = [
  '用法：node scripts/bench/diag.mjs [选项]',
  '',
  '  --scene a,b             场景（缺省 points-1m,terrain-imagery；可用：' + Object.keys(SCENE_SPECS).join(', ') + '）',
  '  --frames <n>            采样帧数（缺省 600，>= 1）',
  '  --warmup <n>            预热帧数（缺省 120，>= 0）',
  '  --profile               开启 CDP CPU Profile（Profiler.setSamplingInterval(100)，输出 profile.cpuprofile）',
  '  --repeat <n>            每场景重复次数（缺省 1；第 k 次目录为 <scene> / <scene>-r<k+1>）',
  '  --out <dir>             输出根目录（缺省 .omc/tmp/perf-diag；实际输出 <dir>/<runId>/<scene>/）',
  '  --gpu-stride <n>        覆写 points-1m 页面的 gpuStride 查询参数（缺省 1 = 与 bench 现状一致）',
  '  --gating <1|0>          追加 gating 查询参数（1=开启、0=关闭 GPU 背压门控；缺省不传 = 页面缺省开启），用于 A/B',
  '  --keep                  保留会话临时工作目录（<scene>/.session/，含 vite.log / chrome.log）',
  '  --json                  stdout 只输出最终 JSON（过程日志走 stderr）',
  '  --help, -h              显示本帮助',
  '',
  '退出码：0 成功｜1 场景失败 / 采集或清理失败｜2 用法或内部异常',
].join('\n');

function parseNonNegInt(raw, flag, { min = 0 } = {}) {
  const text = String(raw ?? '').trim();
  if (!/^\d+$/.test(text)) throw new UsageError(`${flag} 需要非负整数，收到：${JSON.stringify(raw)}`);
  const n = Number(text);
  if (!Number.isSafeInteger(n) || n < min) throw new UsageError(`${flag} 需要 >= ${min} 的整数，收到：${raw}`);
  return n;
}

export function parseDiagArgs(argv = []) {
  const opts = {
    scenes: null, frames: 600, warmup: 120, repeat: 1, profile: false,
    out: DEFAULT_OUT, json: false, keep: false, gpuStride: null, gating: null, help: false,
  };
  const scenes = [];
  const args = Array.isArray(argv) ? argv : [];
  const VALUE = new Map([['--scene', 'scene'], ['--frames', 'frames'], ['--warmup', 'warmup'], ['--repeat', 'repeat'],
    ['--out', 'out'], ['--gpu-stride', 'gpuStride'], ['--gating', 'gating']]);
  const BOOL = new Map([['--profile', 'profile'], ['--json', 'json'], ['--keep', 'keep'], ['--help', 'help'], ['-h', 'help']]);
  for (let i = 0; i < args.length; i++) {
    const raw = args[i];
    const eq = raw.startsWith('--') ? raw.indexOf('=') : -1;
    const name = eq >= 0 ? raw.slice(0, eq) : raw;
    const inline = eq >= 0 ? raw.slice(eq + 1) : undefined;
    if (BOOL.has(name)) {
      if (inline !== undefined) throw new UsageError(`${name} 是布尔开关，不接受值：${JSON.stringify(inline)}`);
      opts[BOOL.get(name)] = true;
      continue;
    }
    if (VALUE.has(name)) {
      let value = inline;
      if (value === undefined) {
        if (i + 1 >= args.length) throw new UsageError(`${name} 缺少参数值`);
        value = args[++i];
      }
      const key = VALUE.get(name);
      if (key === 'scene') {
        const names = String(value).split(',').map((s) => s.trim()).filter(Boolean);
        if (names.length === 0) throw new UsageError('--scene 需要至少一个场景名（逗号分隔）');
        scenes.push(...names);
      } else if (key === 'out') {
        if (!String(value ?? '').trim()) throw new UsageError('--out 需要非空目录路径');
        opts.out = String(value);
      } else if (key === 'frames') opts.frames = parseNonNegInt(value, name, { min: 1 });
      else if (key === 'warmup') opts.warmup = parseNonNegInt(value, name, { min: 0 });
      else if (key === 'repeat') opts.repeat = parseNonNegInt(value, name, { min: 1 });
      else if (key === 'gpuStride') opts.gpuStride = parseNonNegInt(value, name, { min: 1 });
      else if (key === 'gating') {
        if (value !== '0' && value !== '1') throw new UsageError(`${name} 只接受 0 或 1，收到：${JSON.stringify(value)}`);
        opts.gating = value === '1';
      }
      continue;
    }
    if (raw.startsWith('-')) throw new UsageError(`未知参数：${raw}`);
    throw new UsageError(`多余的位置参数：${raw}`);
  }
  if (scenes.length > 0) opts.scenes = [...new Set(scenes)];
  else opts.scenes = Object.keys(SCENE_SPECS);
  const unknown = opts.scenes.filter((s) => !SCENE_SPECS[s]);
  if (unknown.length > 0) throw new UsageError(`未知场景：${unknown.join(', ')}（可用：${Object.keys(SCENE_SPECS).join(', ')}）`);
  return opts;
}

// ── 页面 / 会话工具 ─────────────────────────────────────────────────────────

function engineUrl() {
  return '/@fs/' + REPO.replace(/\\/g, '/') + '/src/index.ts';
}

/** 复刻 scenes/<name>.mjs 的 buildPagePath（页面 warmup/frames 只被页面自带的 sample() 使用，diag 不调 sample()）。 */
function buildPagePath(spec, ctx, opts) {
  const qs = new URLSearchParams({ engineUrl: engineUrl(), warmup: String(ctx.warmup), frames: String(ctx.frames) });
  if (spec.fixture) qs.set('fixture', spec.fixture);
  if (spec.gpuStride !== undefined) qs.set('gpuStride', String(opts.gpuStride ?? spec.gpuStride));
  if (opts.gating !== null && opts.gating !== undefined) qs.set('gating', opts.gating ? '1' : '0');
  if (spec.terrainLevel !== undefined) qs.set('terrainLevel', String(spec.terrainLevel));
  if (spec.settleMs !== undefined) qs.set('settleMs', String(spec.settleMs));
  if (spec.image) qs.set('image', spec.image);
  qs.set('cam', spec.camera);
  return `${spec.pageUrl}?${qs}`;
}

async function withTimeout(promise, ms, what) {
  let timer = null;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`等待 ${what} 超时（${ms} ms）`)), ms); }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function pageErrorsHead(session) {
  try {
    const raw = await session.evaluate('JSON.stringify((window.__errors || []).slice(0, 3))');
    const errs = JSON.parse(raw);
    return Array.isArray(errs) && errs.length > 0 ? errs.join(' | ') : '';
  } catch (e) {
    return `(读取 window.__errors 失败：${(e && e.message) || e})`;
  }
}

async function waitForBench(session, timeoutMs = 120000) {
  const expr = "typeof window.__bench === 'object' && window.__bench !== null && typeof window.__bench.ready !== 'undefined'";
  try {
    await session.waitFor(timeoutMs, expr, 'bench 协议 window.__bench');
  } catch (e) {
    const head = await pageErrorsHead(session);
    throw new Error(String((e && e.message) || e) + '; page __errors: ' + (head || '(空)'));
  }
}

async function bringToFront(session) {
  try {
    await session.cdp.send('Page.bringToFront');
  } catch (e) {
    session.log(`Page.bringToFront 失败（继续，仅影响 rAF 节拍）：${String((e && e.message) || e)}`);
  }
}

/**
 * 注入页面的自包含脚本（用 `toString()` 序列化后经 Runtime.evaluate 执行，不依赖任何外部闭包）。
 * 返回 `{ ok, capture, engine, missed, installed, longTaskSupported, errors, ... }`，并在 window 上留下
 * `window.__perfDiag = { warmup(n), collect(n), stop(), info() }`。
 */
async function pageMain(cfg) {
  'use strict';
  const D = {
    state: 'idle', // idle | warmup | sample | done
    viewer: null, scene: null, tileset: null,
    capture: { viewer: false, scene: false, tileset: false, engineUrl: cfg.engineUrl, boundary: 'none' },
    missed: [], installed: [], errors: [], restores: [],
    frames: [], calls: Object.create(null), cur: null,
    sampleTarget: 0, warmupLeft: 0, samplingEnd: 0, warmupResolve: null, sampleResolve: null,
    longTasks: [], longTaskSupported: false, po: null,
    rafLastTs: null, rafLastInterval: null, rafId: null,
  };
  const round3 = (v) => Math.round(v * 1000) / 1000;
  const errText = (e) => String((e && e.message) || e);
  let api = null;

  function beginFrame() {
    const now = performance.now();
    if (D.cur) flushCur(now);
    if (D.state === 'warmup') {
      if (D.warmupLeft > 0) D.warmupLeft--;
      if (D.warmupLeft <= 0) {
        D.state = 'idle';
        const r = D.warmupResolve; D.warmupResolve = null;
        if (r) r();
      }
      return;
    }
    if (D.state === 'sample') {
      if (D.frames.length >= D.sampleTarget) { finishSample(now); return; }
      D.cur = { t: now, i: D.frames.length, sampled: true, rafInterval: D.rafLastInterval, render: 0, preRender: 0, segments: {} };
    }
  }
  function flushCur(_now) {
    const cur = D.cur; D.cur = null;
    if (!cur || !cur.sampled || D.frames.length >= D.sampleTarget) return;
    const segs = cur.segments;
    const frame = {
      i: cur.i, t: round3(cur.t),
      rafInterval: cur.rafInterval === null || cur.rafInterval === undefined ? null : round3(cur.rafInterval),
      render: round3(segs['render'] || 0), preRender: round3(cur.preRender || 0),
      longTasks: 0, longTaskMs: 0, segments: {},
    };
    for (const k of Object.keys(segs)) frame.segments[k] = round3(segs[k]);
    D.frames.push(frame);
  }
  function finishSample(now) {
    D.cur = null; D.state = 'done'; D.samplingEnd = now;
    const r = D.sampleResolve; D.sampleResolve = null;
    if (r) r();
  }

  // 1) 与页面同一模块 URL（同一模块实例）拿引擎类原型，捕获运行中的实例
  let eng = null;
  let importErr = null;
  try {
    eng = await import(cfg.engineUrl);
  } catch (e) {
    importErr = e;
  }
  if (!eng) {
    // 回退：<script type="module"> 以文档 URL 为基准解析（与页面同一模块实例），再经全局回调取回模块
    try {
      eng = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('module script 15 s 未完成')), 15000);
        window.__perfDiagEngineResolve = (m) => { clearTimeout(timer); resolve(m); };
        const s = document.createElement('script');
        s.type = 'module';
        s.textContent = 'import * as __m from ' + JSON.stringify(cfg.engineUrl) + ';'
          + ' if (window.__perfDiagEngineResolve) window.__perfDiagEngineResolve(__m);';
        s.onerror = () => { clearTimeout(timer); reject(new Error('module script onerror')); };
        document.head.appendChild(s);
      });
    } catch (e2) {
      D.errors.push('加载引擎模块失败: import(): ' + errText(importErr) + '；module script: ' + errText(e2));
      return { ok: false, capture: D.capture, missed: D.missed, installed: D.installed, errors: D.errors };
    }
    try { delete window.__perfDiagEngineResolve; } catch (e) { D.errors.push('清理 __perfDiagEngineResolve 失败: ' + errText(e)); }
  }

  const protoHook = (proto, name, label, cb) => {
    if (!proto || typeof proto[name] !== 'function') {
      D.missed.push({ name: 'capture:' + name, path: label });
      return false;
    }
    const orig = proto[name];
    const w = function (...args) {
      try { cb(this); } catch (e) { D.errors.push('捕获回调失败(' + label + '): ' + errText(e)); }
      return orig.apply(this, args);
    };
    proto[name] = w;
    D.restores.push(() => { if (proto[name] === w) proto[name] = orig; });
    return true;
  };
  // 捕获点均为每帧无条件调用的原型方法（viewer 循环里的 _applyInertia；Scene.render 内的 updateDynamicEntities；
  // 页面 preRender 里的 tileset.update）。页面给 scene.render 绑过 origRender，故不能靠包 Scene.prototype.render 捕获。
  protoHook(eng.Viewer && eng.Viewer.prototype, '_applyInertia', 'Viewer.prototype._applyInertia', (self) => { if (!D.viewer) D.viewer = self; });
  protoHook(eng.Scene && eng.Scene.prototype, 'updateDynamicEntities', 'Scene.prototype.updateDynamicEntities', (self) => { if (!D.scene) D.scene = self; });
  if (cfg.wantTileset) {
    protoHook(eng.Tileset3D && eng.Tileset3D.prototype, 'update', 'Tileset3D.prototype.update', (self) => { if (!D.tileset) D.tileset = self; });
  }
  const framePromise = () => new Promise((res) => requestAnimationFrame(res));
  const capStart = performance.now();
  while ((!D.viewer || !D.scene) && performance.now() - capStart < 3000) await framePromise();
  if (!D.scene && D.viewer) {
    try { D.scene = D.viewer._scene || (D.viewer.scene && typeof D.viewer.scene === 'object' ? D.viewer.scene : null); } catch (e) { D.errors.push('viewer._scene 读取失败: ' + errText(e)); }
  }
  D.capture.viewer = !!D.viewer;
  D.capture.scene = !!D.scene;
  D.capture.tileset = !!D.tileset;
  // 捕获完立即还原原型钩子，避免常驻每帧开销
  for (const r of D.restores.splice(0)) {
    try { r(); } catch (e) { D.errors.push('还原原型钩子失败: ' + errText(e)); }
  }

  // 2) rAF 节拍 + longtask（rAF 回调在 viewer loop 之后注册 → 每帧晚于 loop 执行；
  //    捕获失败时由 ticker 兼任帧边界，保证仍能产出 rafInterval / longTask 数据）
  const rafTick = (ts) => {
    if (D.rafLastTs !== null) D.rafLastInterval = ts - D.rafLastTs;
    D.rafLastTs = ts;
    if (!D.viewer) beginFrame();
    D.rafId = requestAnimationFrame(rafTick);
  };
  D.rafId = requestAnimationFrame(rafTick);
  try {
    if (typeof PerformanceObserver === 'function'
      && Array.isArray(PerformanceObserver.supportedEntryTypes)
      && PerformanceObserver.supportedEntryTypes.indexOf('longtask') >= 0) {
      const po = new PerformanceObserver((list) => {
        for (const e of list.getEntries()) D.longTasks.push({ startTime: e.startTime, duration: e.duration });
      });
      po.observe({ entryTypes: ['longtask'] });
      D.po = po;
      D.longTaskSupported = true;
    }
  } catch (e) {
    D.errors.push('longtask PerformanceObserver 初始化失败: ' + errText(e));
  }

  // 3) 分段计时包装：仅在采样帧生效（warmup 帧直接透传原函数，不取 performance.now）
  const addMs = (name, ms) => {
    if (!D.cur || !D.cur.sampled) return;
    D.cur.segments[name] = (D.cur.segments[name] || 0) + ms;
    D.calls[name] = (D.calls[name] || 0) + 1;
  };
  // 同一 (对象, 方法) 只允许包一次：重复包裹会让该段的调用数与耗时双计（外层把内层的计时再记一遍）。
  const wrappedKeys = new Map();
  const wrap = (obj, key, name, pathLabel, before) => {
    if (!obj) { D.missed.push({ name, path: pathLabel }); return false; }
    let keys = wrappedKeys.get(obj);
    if (!keys) { keys = new Set(); wrappedKeys.set(obj, keys); }
    if (keys.has(key)) {
      D.errors.push(`重复包裹被拒绝：${name}（${pathLabel}）的 ${key} 已被包过`);
      return false;
    }
    const orig = obj[key];
    if (typeof orig !== 'function') { D.missed.push({ name, path: pathLabel }); return false; }
    keys.add(key);
    const w = function (...args) {
      if (before) before(); // 帧边界钩子：无论是否采样都要推进 warmup / sample 状态机
      if (!D.cur || !D.cur.sampled) return orig.apply(this, args);
      const t0 = performance.now();
      try {
        return orig.apply(this, args);
      } finally {
        addMs(name, performance.now() - t0);
      }
    };
    obj[key] = w;
    D.installed.push({ name, path: pathLabel });
    D.restores.push(() => {
      if (obj[key] === w) obj[key] = orig;
    });
    return true;
  };
  const miss = (name, pathLabel) => { D.missed.push({ name, path: pathLabel }); };

  const scene = D.scene;
  const viewer = D.viewer;
  const tileset = D.tileset;

  // 3a) 帧边界：优先挂在 Viewer loop 首步 clock.tick（preRender / render / autoQuality.endFrame 全部落在本帧）；
  //     无 clock 时退回 preRender；捕获失败则用 ticker 兜底。preRender 链式包住页面已设的回调。
  let boundaryInstalled = false;
  if (viewer) {
    if (viewer._clock && typeof viewer._clock.tick === 'function') {
      wrap(viewer._clock, 'tick', 'clock.tick', 'viewer._clock.tick（Viewer loop 首步 = 帧边界）', beginFrame);
      boundaryInstalled = true;
      D.capture.boundary = 'clock.tick';
    } else {
      miss('clock.tick', 'viewer._clock.tick');
    }
    const pagePre = typeof viewer.preRender === 'function' ? viewer.preRender : null;
    const preWrap = function (...args) {
      if (!boundaryInstalled) beginFrame();
      const t0 = performance.now();
      try {
        return pagePre ? pagePre.apply(this, args) : undefined;
      } finally {
        const ms = performance.now() - t0;
        if (D.cur && D.cur.sampled) {
          D.cur.preRender = (D.cur.preRender || 0) + ms;
          addMs('preRender', ms);
        }
      }
    };
    viewer.preRender = preWrap;
    D.installed.push({ name: 'preRender', path: 'viewer.preRender（链式包住页面回调）' });
    D.restores.push(() => { if (viewer.preRender === preWrap) viewer.preRender = pagePre; });
    if (!boundaryInstalled) D.capture.boundary = 'preRender';
    // 显示循环里 scene.render 之外的步骤
    wrap(viewer, '_applyInertia', 'viewer._applyInertia', 'viewer._applyInertia');
    if (viewer._tracker) wrap(viewer._tracker, 'update', 'tracker.update', 'viewer._tracker.update'); else miss('tracker.update', 'viewer._tracker.update');
  } else {
    D.capture.boundary = 'raf-ticker';
    miss('viewer.preRender', 'viewer.preRender（viewer 实例未捕获）');
  }
  if (tileset) {
    wrap(tileset, 'update', 'tileset.update', 'tileset.update（points-1m 页面 preRender 内）');
  } else if (cfg.wantTileset) {
    miss('tileset.update', 'Tileset3D.prototype.update 捕获的实例（points-1m）');
  }

  // 3b) 场景内部（顺序按 src/scene/Scene.ts render() 的调用次序；parent 段 inclusive 含子段）
  if (scene) {
    wrap(scene, 'render', 'render', 'scene.render（页面已包一层 cpuSamples 计时）');
    wrap(scene, '_uploadCameraUBO', 'scene._uploadCameraUBO', 'scene._uploadCameraUBO');
    if (scene.camera) {
      wrap(scene.camera, 'updateFlight', 'camera.updateFlight', 'scene.camera.updateFlight（Viewer loop）');
    } else miss('camera.updateFlight', 'scene.camera.updateFlight');
    const lp = scene._lightingPass;
    if (lp) {
      wrap(lp, 'updateLights', 'lighting.updateLights', 'scene._lightingPass.updateLights');
      // updateCamera / execute 由下方 pass 循环统一包裹（同一实例只包一次；曾在此再包一层 → 调用数 / 耗时双计）
    } else {
      miss('lighting.updateLights', 'scene._lightingPass.updateLights（initialize 前为 null）');
    }
    const taa = scene._taa; // 不走 scene.taa getter（getter 会惰性创建）；render 首帧后已存在
    if (taa) {
      wrap(taa, 'beginFrame', 'taa.beginFrame', 'scene._taa.beginFrame（TAA 关时不调）');
      wrap(taa, 'endFrame', 'taa.endFrame', 'scene._taa.endFrame（TAA 关时不调）');
      wrap(taa, 'packParams', 'taa.packParams', 'scene._taa.packParams（TAA 关时不调）');
    } else miss('taa.beginFrame', 'scene._taa（惰性创建；TAA 从未访问时不存在）');
    const taaPass = scene._taaPassInstance;
    if (taaPass) {
      wrap(taaPass, 'beginFrame', 'taaPass.beginFrame', 'scene._taaPassInstance.beginFrame');
      wrap(taaPass, 'execute', 'taaPass.execute', 'scene._taaPassInstance.execute');
      wrap(taaPass, 'endFrame', 'taaPass.endFrame', 'scene._taaPassInstance.endFrame');
    } else miss('taaPass.beginFrame', 'scene._taaPassInstance（惰性创建；TAA 关时不存在）');

    const globe = scene.globe;
    if (globe) {
      wrap(globe, 'update', 'globe.update', 'scene.globe.update');
      wrap(globe, '_flushRetiredPrimitives', 'globe._flushRetiredPrimitives', 'scene.globe._flushRetiredPrimitives');
      wrap(globe, '_syncTilePrimitives', 'globe._syncTilePrimitives', 'scene.globe._syncTilePrimitives');
      wrap(globe, '_syncTerrainPrimitives', 'globe._syncTerrainPrimitives', 'scene.globe._syncTerrainPrimitives');
      wrap(globe, '_syncPolarFills', 'globe._syncPolarFills', 'scene.globe._syncPolarFills');
      const tl = globe.terrainLayer;
      if (tl) wrap(tl, 'update', 'terrainLayer.update', 'scene.globe.terrainLayer.update');
      else miss('terrainLayer.update', 'scene.globe.terrainLayer（未挂地形）');
      const layers = globe.layers;
      const rl = layers && layers.renderLayer;
      if (rl) {
        wrap(rl, 'update', 'imagery.renderLayer.update', 'scene.globe.layers.renderLayer.update');
        wrap(rl, '_launchRequests', 'imagery.renderLayer._launchRequests', 'scene.globe.layers.renderLayer._launchRequests');
        wrap(rl, '_flushUploads', 'imagery.renderLayer._flushUploads', 'scene.globe.layers.renderLayer._flushUploads（纹理上传）');
      } else miss('imagery.renderLayer.update', 'scene.globe.layers.renderLayer（无影像层）');
      let li = 0;
      try {
        for (const l of (layers || [])) {
          if (l && l !== rl) {
            wrap(l, 'update', 'imagery.layer[' + li + '].update', 'scene.globe.layers[' + li + '].update');
            wrap(l, '_flushUploads', 'imagery.layer[' + li + ']._flushUploads', 'scene.globe.layers[' + li + ']._flushUploads');
          }
          li++;
        }
      } catch (e) {
        D.errors.push('遍历 globe.layers 失败: ' + errText(e));
      }
    } else miss('globe.update', 'scene.globe');

    if (scene.shadow) {
      wrap(scene.shadow, 'updateFrame', 'shadow.updateFrame', 'scene.shadow.updateFrame');
      wrap(scene.shadow, 'execute', 'shadow.execute', 'scene.shadow.execute');
    } else miss('shadow.updateFrame', 'scene.shadow');
    wrap(scene, '_syncLocalLighting', 'scene._syncLocalLighting', 'scene._syncLocalLighting');
    wrap(scene, 'updateDynamicEntities', 'scene.updateDynamicEntities', 'scene.updateDynamicEntities');
    wrap(scene, '_encodeRenderPasses', 'scene._encodeRenderPasses', 'scene._encodeRenderPasses（pass 循环 inclusive）');
    wrap(scene, '_executeSsao', 'scene._executeSsao', 'scene._executeSsao');
    wrap(scene, '_encodeTaaFrame', 'scene._encodeTaaFrame', 'scene._encodeTaaFrame（TAA 关时不调）');

    // pass 循环：按 _renderPasses 身份映射到具名 pass；未登记的 pass 记 pass.other[i]
    const passDefs = [
      ['gbuffer', scene._gbufferPass, '_gbufferPass'], ['lighting', scene._lightingPass, '_lightingPass'],
      ['background', scene._backgroundPass, '_backgroundPass'], ['splat', scene._splatPass, '_splatPass'],
      ['pointCloud', scene._pointCloudPass, '_pointCloudPass'], ['overlay', scene._overlayPass, '_overlayPass'],
      ['transparent', scene._transparentPass, '_transparentPass'],
    ];
    const seen = new Set();
    for (const [tag, p, field] of passDefs) {
      if (!p) { miss('pass.' + tag + '.execute', 'scene.' + field + '（惰性/未创建）'); continue; }
      if (seen.has(p)) continue;
      seen.add(p);
      wrap(p, 'updateCamera', 'pass.' + tag + '.updateCamera', 'scene.' + field + '.updateCamera');
      wrap(p, 'execute', 'pass.' + tag + '.execute', 'scene.' + field + '.execute');
    }
    if (Array.isArray(scene._renderPasses)) {
      scene._renderPasses.forEach((p, i) => {
        if (!p || seen.has(p)) return;
        seen.add(p);
        wrap(p, 'execute', 'pass.other[' + i + '].execute', 'scene._renderPasses[' + i + '].execute');
      });
    }
    if (scene._ssaoPass) {
      wrap(scene._ssaoPass, 'updateCamera', 'pass.ssao.updateCamera', 'scene._ssaoPass.updateCamera');
      wrap(scene._ssaoPass, 'execute', 'pass.ssao.execute', 'scene._ssaoPass.execute');
    } else miss('pass.ssao.execute', 'scene._ssaoPass（惰性创建；SSAO 关时不存在）');

    if (scene.effects) {
      wrap(scene.effects, 'execute', 'effects.execute', 'scene.effects.execute');
      wrap(scene.effects, 'executeLayer', 'effects.executeLayer', 'scene.effects.executeLayer（TAA 开时走）');
    } else miss('effects.execute', 'scene.effects');
    if (scene._postProcess) wrap(scene._postProcess, 'execute', 'postProcess.execute', 'scene._postProcess.execute（HDR 关时不调）');
    else miss('postProcess.execute', 'scene._postProcess（惰性创建；从未访问 postProcess 时不存在）');
    const gt = scene._gpuTimer;
    if (gt) {
      wrap(gt, 'beginFrame', 'gpuTimer.beginFrame', 'scene._gpuTimer.beginFrame（仅 seq % stride === 0 的帧）');
      wrap(gt, 'endFrame', 'gpuTimer.endFrame', 'scene._gpuTimer.endFrame（含 resolve + copyToStaging）');
      wrap(gt, 'readback', 'gpuTimer.readback', 'scene._gpuTimer.readback（mapAsync 发起）');
    } else miss('gpuTimer.readback', 'scene._gpuTimer（gpuTiming 关 / 不支持 timestamp-query）');
    const aq = scene.autoQuality;
    if (aq) {
      wrap(aq, 'armDisplayFrame', 'autoQuality.armDisplayFrame', 'scene.autoQuality.armDisplayFrame（Viewer loop）');
      wrap(aq, 'beginFrameEncode', 'autoQuality.beginFrameEncode', 'scene.autoQuality.beginFrameEncode');
      wrap(aq, 'endFrameEncode', 'autoQuality.endFrameEncode', 'scene.autoQuality.endFrameEncode');
      wrap(aq, 'afterFrameSubmit', 'autoQuality.afterFrameSubmit', 'scene.autoQuality.afterFrameSubmit');
      wrap(aq, 'endFrame', 'autoQuality.endFrame', 'scene.autoQuality.endFrame（Viewer loop）');
    } else miss('autoQuality.endFrame', 'scene.autoQuality');
    const ctx = scene._context || (viewer && viewer._context);
    if (ctx) {
      wrap(ctx, 'getCurrentTextureView', 'context.getCurrentTextureView', 'scene._context.getCurrentTextureView（交换链取帧）');
      wrap(ctx, 'submit', 'context.submit', 'scene._context.submit（queue.submit）');
      wrap(ctx, 'writeBuffer', 'context.writeBuffer', 'scene._context.writeBuffer（queue.writeBuffer 累加）');
    } else miss('context.submit', 'scene._context');
  } else {
    miss('render', 'scene.render（scene 实例未捕获）');
  }

  function snapshot(withFrames) {
    const out = {
      ok: true,
      scene: cfg.sceneName,
      capture: D.capture,
      engine: { moduleUrl: cfg.engineUrl },
      missed: D.missed.slice(),
      installed: D.installed.map((x) => ({ name: x.name, path: x.path, calls: D.calls[x.name] || 0 })),
      frameCount: D.frames.length,
      longTaskSupported: D.longTaskSupported,
      errors: D.errors.slice(),
    };
    // GPU 背压门控留痕（Viewer.getDiagnostics().viewer）：帧级分位按每个 rAF 记，被门控跳过的 rAF render=0，
    // 读 p50/p95 时要知道有多少帧没真渲染。
    try {
      const vd = D.viewer && typeof D.viewer.getDiagnostics === 'function' ? D.viewer.getDiagnostics() : null;
      const w = vd && vd.viewer;
      if (w && typeof w === 'object') {
        out.gating = {
          enabled: w.gpuBackpressureGating === true,
          gatedFrames: typeof w.gpuGatedFrames === 'number' ? w.gpuGatedFrames : null,
          heldFrames: typeof w.gpuHeldFrames === 'number' ? w.gpuHeldFrames : null,
        };
      }
    } catch (e) {
      out.errors.push('读取门控诊断失败: ' + errText(e));
    }
    if (withFrames) out.frames = D.frames.slice();
    return out;
  }

  api = {
    async warmup(n) {
      const count = Math.max(0, Math.floor(Number(n) || 0));
      if (D.state === 'sample') return { ok: false, error: 'warmup() 在采样中调用' };
      D.cur = null;
      D.frames = [];
      if (count === 0) { D.state = 'idle'; return { ok: true }; }
      D.state = 'warmup';
      D.warmupLeft = count;
      await new Promise((res) => { D.warmupResolve = res; });
      return { ok: true };
    },
    async collect(n) {
      const count = Math.max(1, Math.floor(Number(n) || 1));
      D.cur = null;
      D.frames = [];
      D.calls = Object.create(null);
      D.longTasks = [];
      D.sampleTarget = count;
      D.state = 'sample';
      await new Promise((res) => { D.sampleResolve = res; });
      // 等 PerformanceObserver 尾批回调落地，再按帧时间窗归属 longtask
      await new Promise((res) => setTimeout(res, 30));
      const end = D.samplingEnd || performance.now();
      for (let k = 0; k < D.frames.length; k++) {
        const start = D.frames[k].t;
        const stop = k + 1 < D.frames.length ? D.frames[k + 1].t : end;
        let cnt = 0; let ms = 0;
        for (const lt of D.longTasks) {
          if (lt.startTime >= start && lt.startTime < stop) { cnt++; ms += lt.duration; }
        }
        D.frames[k].longTasks = cnt;
        D.frames[k].longTaskMs = round3(ms);
      }
      return snapshot(true);
    },
    stop() {
      if (D.rafId !== null) { cancelAnimationFrame(D.rafId); D.rafId = null; }
      if (D.po) {
        try { D.po.disconnect(); } catch (e) { D.errors.push('longtask observer disconnect 失败: ' + errText(e)); }
        D.po = null;
      }
      let restored = 0;
      for (const r of D.restores.splice(0)) {
        try { r(); restored++; } catch (e) { D.errors.push('还原段包装失败: ' + errText(e)); }
      }
      D.state = 'done';
      return { restored, errors: D.errors.slice() };
    },
    info() { return snapshot(false); },
  };
  window.__perfDiag = api;
  return api.info();
}

// ── 单场景执行：会话 → 注入 → 预热 →（可选 Profiler）→ 采集 → 聚合 → 落盘 ─────

function formatStamp(date) {
  const p = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}${p(date.getMonth() + 1)}${p(date.getDate())}-${p(date.getHours())}${p(date.getMinutes())}${p(date.getSeconds())}`;
}

async function runOneScene(sceneName, { args, log, repeatIndex, runDir }) {
  const t0 = performance.now();
  const spec = SCENE_SPECS[sceneName];
  const dirName = repeatIndex === 0 ? sceneName : `${sceneName}-r${repeatIndex + 1}`;
  const sceneDir = path.join(runDir, dirName);
  fs.mkdirSync(sceneDir, { recursive: true });
  const errors = [];
  const files = { frames: null, segments: null, profile: null, summary: path.join(dirName, 'summary.md') };
  const ctx = {
    log: (line) => log(`[diag ${dirName}] ${line}`),
    // 会话临时目录单独放 <scene>/.session/<name>/：withBenchSession 清理成功时会删掉 <name>/（父目录 .session/ 会留下空壳）；失败 / --keep 时保留复现日志
    runDir: path.join(sceneDir, '.session'),
    repeat: args.repeat, warmup: args.warmup, frames: args.frames,
    args: { keep: args.keep },
    repoRoot: REPO, scene: sceneName, repeatIndex,
  };
  if (spec.needPointsFixture) {
    try {
      await ensurePointsFixture({ runDir: path.dirname(FIXTURES_DIR), force: false, log: ctx.log });
    } catch (e) {
      errors.push({ kind: 'fixture', message: `points-1m 夹具准备失败：${(e && e.message) || e}` });
    }
  }
  const pagePath = buildPagePath(spec, ctx, args);
  const cfg = { engineUrl: engineUrl(), sceneName, wantTileset: !!spec.wantTileset };
  const gpuStride = spec.gpuStride !== undefined ? (args.gpuStride ?? spec.gpuStride) : null;
  const report = {
    scene: sceneName, repeatIndex, dirName, ok: false, error: null, durationMs: 0,
    config: { warmup: args.warmup, frames: args.frames, profile: !!args.profile, gpuStride, pagePath },
    capture: null, installed: [], missed: [], frameStats: null, segments: null, spikes: null,
    profile: null, profileError: null, errors, cleanup: null, files,
  };
  let raw = null;
  let out = null;
  let profileRaw = null;
  try {
    out = await withBenchSession(ctx, { name: 'diag', pagePath }, async (session) => {
      await waitForBench(session, 120000);
      await bringToFront(session);
      let readyInfo = null;
      try {
        readyInfo = await withTimeout(session.evaluate('window.__bench.ready'), spec.readyTimeoutMs, `${sceneName} 页面 ready`);
      } catch (e) {
        const head = await pageErrorsHead(session);
        throw new Error(String((e && e.message) || e) + (head ? '; page __errors: ' + head : ''));
      }
      // 注入：pageMain 自包含，经 toString() 序列化后在页面主世界执行
      const boot = await withTimeout(session.evaluate(`(${pageMain.toString()})(${JSON.stringify(cfg)})`), 60000, '注入分段计时');
      if (!boot || boot.ok !== true) {
        const msg = boot && Array.isArray(boot.errors) && boot.errors.length > 0 ? boot.errors.join(' | ') : '注入脚本返回 ok!=true';
        throw new Error('注入失败：' + msg);
      }
      const warm = await withTimeout(session.evaluate(`window.__perfDiag.warmup(${args.warmup})`), 180000, '预热帧');
      if (!warm || warm.ok !== true) throw new Error(`warmup 失败：${JSON.stringify(warm)}`);
      let profStarted = false;
      if (args.profile) {
        await session.cdp.send('Profiler.enable');
        await session.cdp.send('Profiler.setSamplingInterval', { interval: 100 });
        await session.cdp.send('Profiler.start');
        profStarted = true;
      }
      let collected = null;
      let collectErr = null;
      try {
        collected = await withTimeout(session.evaluate(`window.__perfDiag.collect(${args.frames})`), 600000, `采集 ${args.frames} 帧`);
      } catch (e) {
        collectErr = e;
      }
      // Profiler.stop / disable：无论采集成败都要收尾，失败进 errors（不吞）
      if (profStarted) {
        try {
          const stopped = await session.cdp.send('Profiler.stop');
          if (!stopped || !stopped.profile) errors.push({ kind: 'profile', message: 'Profiler.stop 未返回 profile' });
          else profileRaw = stopped.profile;
        } catch (e) {
          errors.push({ kind: 'profile', message: `Profiler.stop 失败：${(e && e.message) || e}` });
        }
        try {
          await session.cdp.send('Profiler.disable');
        } catch (e) {
          errors.push({ kind: 'profile', message: `Profiler.disable 失败：${(e && e.message) || e}` });
        }
      }
      // 还原页面包裹（采集失败也还原，不留修改过的页面）
      try {
        const st = await session.evaluate('window.__perfDiag.stop()');
        if (st && Array.isArray(st.errors)) for (const m of st.errors) errors.push({ kind: 'inject', message: String(m) });
      } catch (e) {
        errors.push({ kind: 'inject', message: `还原页面包装失败：${(e && e.message) || e}` });
      }
      let pageErrors = [];
      try {
        const parsed = JSON.parse(await session.evaluate('JSON.stringify(window.__errors || [])'));
        if (Array.isArray(parsed)) pageErrors = parsed.map(String);
      } catch (e) {
        errors.push({ kind: 'page', message: `读取 window.__errors 失败：${(e && e.message) || e}` });
      }
      if (collectErr) throw collectErr;
      return { readyInfo, boot, collected, profileRaw, pageErrors };
    });
    raw = out.result;
  } catch (e) {
    report.error = String((e && e.stack) || e);
  }
  if (out) {
    report.cleanup = out.cleanup || null;
    if (out.error && !report.error) report.error = String((out.error && out.error.stack) || out.error);
    for (const m of (out.cdpErrors || [])) errors.push({ kind: 'cdp', message: String(m) });
    if (out.cleanup && !cleanupIsClean(out.cleanup)) {
      errors.push({ kind: 'cleanup', message: `Chrome/vite 清理不净：${JSON.stringify(out.cleanup)}` });
    }
  }
  if (raw) {
    const boot = raw.boot || {};
    report.capture = boot.capture || null;
    report.installed = Array.isArray(boot.installed) ? boot.installed : [];
    report.missed = Array.isArray(boot.missed) ? boot.missed : [];
    for (const m of (boot.errors || [])) errors.push({ kind: 'inject', message: String(m) });
    for (const m of (raw.pageErrors || [])) errors.push({ kind: 'page', message: String(m) });
    if (!report.capture || (!report.capture.viewer && !report.capture.scene)) {
      errors.push({ kind: 'capture', message: 'viewer / scene 实例未捕获（引擎模块实例不一致或页面未在渲染）：只有 rAF / longtask 数据，无分段数据' });
    }
    const collected = raw.collected;
    // collected.installed 带采样窗口内的 calls 计数（boot.installed 是采集前的 0）
    report.installed = collected && Array.isArray(collected.installed) ? collected.installed : report.installed;
    const frames = collected && Array.isArray(collected.frames) ? collected.frames : [];
    if (frames.length < args.frames) {
      errors.push({ kind: 'collect', message: `采集帧数不足：期望 ${args.frames}，实得 ${frames.length}` });
    }
    report.frameStats = {
      warmup: args.warmup, frames: frames.length,
      longTaskSupported: !!(collected && collected.longTaskSupported),
      gating: collected && collected.gating && typeof collected.gating === 'object' ? collected.gating : null,
      metrics: frameMetricSummary(frames, FRAME_METRICS),
    };
    const rows = mergeSegmentMeta(segmentTable(frames), report.installed);
    report.segments = { rows, missed: report.missed };
    report.spikes = {
      render: spikeBreakdown(frames, { metric: 'render' }),
      rafInterval: spikeBreakdown(frames, { metric: 'rafInterval' }),
    };
    const header = { schema: DIAG_SCHEMA, scene: sceneName, repeatIndex, generatedAt: new Date().toISOString() };
    try {
      fs.writeFileSync(path.join(sceneDir, 'frames.json'), JSON.stringify({
        ...header, warmup: args.warmup, requestedFrames: args.frames, frameCount: frames.length,
        longTaskSupported: report.frameStats.longTaskSupported, gating: report.frameStats.gating, capture: report.capture,
        installed: report.installed, missed: report.missed, frames,
      }, null, 1) + '\n');
      files.frames = path.join(dirName, 'frames.json');
    } catch (e) {
      errors.push({ kind: 'write', message: `写 frames.json 失败：${(e && e.message) || e}` });
    }
    try {
      fs.writeFileSync(path.join(sceneDir, 'segments.json'), JSON.stringify({ ...header, rows, missed: report.missed }, null, 2) + '\n');
      files.segments = path.join(dirName, 'segments.json');
    } catch (e) {
      errors.push({ kind: 'write', message: `写 segments.json 失败：${(e && e.message) || e}` });
    }
    if (args.profile) {
      if (raw.profileRaw) {
        const agg = aggregateProfile(raw.profileRaw, { repoRoot: REPO, topN: 40 });
        report.profile = agg;
        if (!agg.ok) report.profileError = agg.error || '聚合失败';
        try {
          fs.writeFileSync(path.join(sceneDir, 'profile.cpuprofile'), JSON.stringify(raw.profileRaw));
          files.profile = path.join(dirName, 'profile.cpuprofile');
        } catch (e) {
          errors.push({ kind: 'write', message: `写 profile.cpuprofile 失败：${(e && e.message) || e}` });
        }
      } else {
        report.profileError = '未取得 profile（Profiler 未返回）';
      }
    }
  }
  report.durationMs = Math.round(performance.now() - t0);
  report.ok = report.error === null && errors.length === 0;
  if (!report.ok && report.error === null) report.error = errors.map((e) => `[${e.kind}] ${e.message}`).join('; ');
  try {
    fs.writeFileSync(path.join(runDir, files.summary), renderSceneSummary(report));
  } catch (e) {
    report.ok = false;
    errors.push({ kind: 'write', message: `写 summary.md 失败：${(e && e.message) || e}` });
  }
  return report;
}

async function main() {
  const args = parseDiagArgs(process.argv.slice(2));
  if (args.help) {
    console.log(HELP_TEXT);
    return EXIT.OK;
  }
  const startedMs = Date.now();
  const startedPerf = performance.now();
  const runId = formatStamp(new Date(startedMs));
  const runDir = path.join(path.resolve(REPO, args.out), runId);
  fs.mkdirSync(runDir, { recursive: true });
  const log = (line) => {
    const text = String(line);
    if (args.json) process.stderr.write(`${text}\n`);
    else process.stdout.write(`${text}\n`);
  };
  log(`[diag] runId=${runId} dir=${rel(runDir)} scenes=${args.scenes.join(',')} frames=${args.frames} warmup=${args.warmup} repeat=${args.repeat} profile=${args.profile} gpuStride=${args.gpuStride ?? '(场景缺省)'}`);
  const scenes = [];
  for (const name of args.scenes) {
    for (let r = 0; r < args.repeat; r++) {
      log(`[diag] ${name}${args.repeat > 1 ? ` #${r + 1}/${args.repeat}` : ''}: 开始`);
      const res = await runOneScene(name, { args, log, repeatIndex: r, runDir });
      scenes.push(res);
      log(`[diag] ${res.dirName}: ${res.ok ? 'OK' : `FAIL — ${String(res.error || '').split('\n')[0]}`}`);
      for (const e of res.errors) log(`[diag]   ${e.kind}: ${e.message}`);
    }
  }
  const ok = scenes.length > 0 && scenes.every((s) => s.ok === true);
  const run = {
    tool: 'bench-diag', schema: DIAG_SCHEMA, runId, startedAt: new Date(startedMs).toISOString(),
    durationMs: Math.round(performance.now() - startedPerf), args, ok, scenes,
  };
  fs.writeFileSync(path.join(runDir, 'summary.md'), renderRunSummary(run));
  fs.writeFileSync(path.join(runDir, 'diag.json'), JSON.stringify(run, null, 2) + '\n');
  if (args.json) {
    console.log(JSON.stringify(run, null, 2));
  } else {
    log(`[diag] ${ok ? 'OK' : 'FAIL'} → ${rel(path.join(runDir, 'summary.md'))}（JSON：${rel(path.join(runDir, 'diag.json'))}）`);
  }
  return ok ? EXIT.OK : EXIT.FAIL;
}

export { pageMain, buildPagePath, SCENE_SPECS, HELP_TEXT };

// 仅作为 CLI 直接执行时才跑 main（被单测 / 自检脚本 import 时不启动浏览器）
const isMain = typeof process.argv[1] === 'string' && process.argv[1]
  && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().then((code) => {
    process.exit(code);
  }).catch((e) => {
    if (e instanceof UsageError) console.error(`[diag] ${e.message}`);
    else console.error('[diag] 顶层异常:', (e && e.stack) || e);
    process.exit(EXIT.USAGE);
  });
}
