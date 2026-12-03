// dragtest.mjs — 相机拖拽实测：同一条合成拖拽序列分别打到 CesiumJS 参照页与引擎页，记录相机位姿。
// 语义移植自 .omc/tmp/midtilt/dragtest.py（2026-12-02 中键对齐时验证有效）。
//
// 用法：node scripts/cesium-parity/dragtest.mjs <cesium|engine> <url> <pose> <cases.json> <out.json>
//   pose ∈ POSES（见下）；cases.json：[{"name":"mid_down80","dx":0,"dy":80,"steps":10,"button":"middle",
//   "stepDelay":0.06,"ctrl":false}, ...]（CSS px；dx>0 右、dy>0 下）
// 输出 JSON：{kind,url,pose,viewport,ctrl,ready,cases:[{case,start_xy,before,pivot_at_start,steps[{i,x,y,pose}],
//   end,press_to_release_ms,pivot_used,pivot_proj_after_end,after_mouseup[{t,pose}],pivot_proj_final}]}
//
// 关键语义（与 Cesium 对照时缺一不可）：
//  · 每个 case 的按下位置错开 (7·idx, 3·idx) px：Cesium 用「按下位置变化」判定新拖拽并重置粘性状态
//    （_tiltOnEllipsoid/_looking/_tiltCenterMousePosition），同像素连按会把上一段的 look 回退泄漏到下一段。
//  · 快速甩动（stepDelay ≤ 0.02）不逐步读位姿，只给最后一步补——否则 CDP 往返会把按住时长推到 0.4 s 惯性门槛。
//  · 引擎 setView 的 pitch 基准与 Cesium 的差异用 POSES 里的补偿机位消除（见 README「已知怪癖」）。

import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { closeBrowser, ensureChrome, openTab, sleep } from './cdp.mjs';

// ── 引擎侧 JS：归一化 ECEF → WGS84 大地坐标 + ENU 航向/俯仰（度）────────────────
export const ENGINE_POSE_JS = `(() => {
  const cam = window.viewer.scene.camera;
  const p = cam.position, d = cam.direction, u = cam.up;
  if (!p || !d) return { err: 'no camera' };
  const a = 6378137.0, f = 1 / 298.257223563, e2 = f * (2 - f);
  const X = p.x * a, Y = p.y * a, Z = p.z * a;
  const lon = Math.atan2(Y, X), hyp = Math.hypot(X, Y);
  let lat = Math.atan2(Z, hyp * (1 - e2)), h = 0, N = a;
  for (let i = 0; i < 8; i++) {
    const sl = Math.sin(lat); N = a / Math.sqrt(1 - e2 * sl * sl);
    h = hyp / Math.cos(lat) - N;
    lat = Math.atan2(Z, hyp * (1 - e2 * N / (N + h)));
  }
  const sl = Math.sin(lat), cl = Math.cos(lat), lo = Math.sin(lon), co = Math.cos(lon);
  const E = { x: -lo, y: co, z: 0 }, Nv = { x: -sl * co, y: -sl * lo, z: cl }, U = { x: cl * co, y: cl * lo, z: sl };
  const dot = (v, w) => v.x * w.x + v.y * w.y + v.z * w.z;
  const pitch = Math.asin(Math.max(-1, Math.min(1, dot(d, U))));
  const heading = Math.atan2(dot(d, E), dot(d, Nv));
  const R = 180 / Math.PI;
  return { lon: lon * R, lat: lat * R, height: h, heading: ((heading * R) + 360) % 360, pitch: pitch * R };
})()`;
export const ENGINE_SET_POSE_JS = `((p) => { const c = window.viewer.scene.camera; if (c.cancelFlight) c.cancelFlight();
  c.setView({ destination: { lon: p.lon, lat: p.lat, height: p.height },
              orientation: { heading: p.heading * Math.PI / 180, pitch: p.pitch * Math.PI / 180, roll: 0 } });
  return true; })(__P__)`;
export const CESIUM_SET_POSE_JS = '((p) => window.__setPose(p))(__P__)';
export const CESIUM_POSE_JS = 'window.__pose()';
export const CESIUM_PICK_JS = '((xy) => window.__pick(xy.x, xy.y))(__P__)';
export const CESIUM_PROJECT_JS = '((llh) => window.__project(llh.lon, llh.lat, llh.height))(__P__)';
// 引擎侧拾取/投影：按需用环境变量注入（ENGINE_PICK_JS / ENGINE_PROJECT_JS，含 __P__ 占位）；缺省返回 null。
export const ENGINE_PICK_JS = process.env.ENGINE_PICK_JS || '(() => null)(__P__)';
export const ENGINE_PROJECT_JS = process.env.ENGINE_PROJECT_JS || '(() => null)(__P__)';

const fill = (tpl, obj) => tpl.replace('__P__', JSON.stringify(obj));

export const POSES = {
  // P3：14 km 斜视（≤15000 → Cesium 走 tilt3DOnTerrain 路径，按下位置拾取 pivot）
  P3: { lon: 110.95, lat: 30.45, height: 14000, heading: 22, pitch: -28 },
  // P8：20 km（>15000 → tilt3DOnEllipsoid 路径，屏幕中心 pivot）
  P8: { lon: 110.95, lat: 30.45, height: 20000, heading: 22, pitch: -28 },
  // P6 低空 3 km；P7 光谷 600 m（贴地钳制 / 碰撞检测）
  P6: { lon: 110.95, lat: 30.45, height: 3000, heading: 0, pitch: -35 },
  P7: { lon: 114.393, lat: 30.499, height: 600, heading: 0, pitch: -20 },
  // 引擎侧机位（与 Cesium 同名机位对比）。2026-12-03 起 fov 与 pitch 基准均已对齐 Cesium，无需补偿；
  // 保留别名以兼容旧命令行。
  P3c: { lon: 110.95, lat: 30.45, height: 14000, heading: 22, pitch: -28 },
  P8c: { lon: 110.95, lat: 30.45, height: 20000, heading: 22, pitch: -28 },
  P6c: { lon: 110.95, lat: 30.45, height: 3000, heading: 0, pitch: -35 },
  P7c: { lon: 114.393, lat: 30.499, height: 600, heading: 0, pitch: -20 },
  // 地下 / 水下机位（Cesium isCameraUnderground = 相机低于 globe.getHeight）：
  // UG：宜昌山区地形下 ~400 m（两侧都用 ArcGIS 地形：参照页 ?terrain=1，引擎 14_terrain.html?terrain=arcgis）；
  // U5：海面下 5 m（无地形，地表 = 椭球 h=0）。参照页须加 &collision=0（Cesium 默认碰撞检测会把地下相机抬到地表 +1 m）。
  UG: { lon: 110.95, lat: 30.45, height: 100, heading: 0, pitch: -20 },
  U5: { lon: 110.95, lat: 30.45, height: -5, heading: 0, pitch: -20 },
};

class Side {
  constructor(kind, tab) {
    this.kind = kind;
    this.tab = tab;
    this.setPoseJs = kind === 'cesium' ? CESIUM_SET_POSE_JS : ENGINE_SET_POSE_JS;
    this.poseJs = kind === 'cesium' ? CESIUM_POSE_JS : ENGINE_POSE_JS;
    this.pickJs = kind === 'cesium' ? CESIUM_PICK_JS : ENGINE_PICK_JS;
    this.projectJs = kind === 'cesium' ? CESIUM_PROJECT_JS : ENGINE_PROJECT_JS;
  }
  pose() { return this.tab.js(this.poseJs); }
  async setPose(p) {
    await this.tab.js(fill(this.setPoseJs, p));
    await sleep(400);
    return this.pose();
  }
  pick(x, y) { return this.tab.js(fill(this.pickJs, { x, y })); }
  project(llh) { return this.tab.js(fill(this.projectJs, llh)); }
}

async function waitReady(tab, kind, terrain) {
  if (kind === 'cesium') {
    const ok = await tab.waitJs('window.__refReady === true', 90);
    const err = await tab.js('window.__refError');
    if (err) throw new Error(`cesium init failed: ${String(err).slice(0, 200)}`);
    if (terrain) await tab.waitJs('window.__tilesLoaded() === true', 90);
    else await sleep(2500); // 影像瓦片
    return ok;
  }
  const ok = await tab.waitJs('window.__DEMO_OK === true', 75);
  await sleep(3000);
  return ok;
}

// 按下 → 分步移动 → 松开；返回每步后的位姿（快速甩动只在最后一步记位姿）。
async function drag(side, x0, y0, dx, dy, steps, button = 'middle', stepDelay = 0.06, ctrl = false) {
  const tab = side.tab;
  const buttons = { left: 1, middle: 4, right: 2 }[button];
  if (!buttons) throw new Error(`未知按钮 ${button}`);
  const mods = ctrl ? 2 : 0;
  const out = { steps: [] };
  await tab.call('Input.dispatchMouseEvent', { type: 'mouseMoved', x: x0, y: y0, button: 'none', buttons: 0, modifiers: mods });
  await sleep(30);
  await tab.call('Input.dispatchMouseEvent', { type: 'mousePressed', x: x0, y: y0, button, buttons, clickCount: 1, modifiers: mods });
  const tPress = Date.now();
  await sleep(30);
  const sx = steps ? dx / steps : 0;
  const sy = steps ? dy / steps : 0;
  const fast = stepDelay <= 0.02;
  let x = x0, y = y0;
  for (let i = 1; i <= steps; i++) {
    x = x0 + sx * i; y = y0 + sy * i;
    await tab.call('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', buttons, modifiers: mods });
    if (stepDelay > 0) await tab.pump(stepDelay);
    // 快速甩动：末步位姿必须在 mouseReleased **之前**读——松手后 Cesium 的 maintainInertia 按帧应用，
    // 若松手与读数之间插入一帧，「松手前」样本会多含一帧惯性（= 末次位移×0.5 ≈ 整段 10%），
    // 每步比值判据随机出现 0.909（2026-12-03 检查 agent 实证）。读前先让一帧处理完本次移动。
    const last = i === steps;
    const pose = fast ? (last ? (await tab.pump(0.02), await side.pose()) : null) : await side.pose();
    out.steps.push({ i, x, y, pose });
  }
  await tab.call('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button, buttons: 0, clickCount: 1, modifiers: mods });
  out.press_to_release_ms = Date.now() - tPress;
  out.end = { x, y };
  return out;
}

async function runCase(side, name, c, vp, idx) {
  const x0 = Math.round(vp.w * 0.5) + 7 * idx;
  const y0 = Math.round(vp.h * 0.55) + 3 * idx;
  const before = await side.pose();
  const pivot = await side.pick(x0, y0);
  const res = { case: name, start_xy: [x0, y0], before, pivot_at_start: pivot };
  Object.assign(res, await drag(side, x0, y0, Number(c.dx || 0), Number(c.dy || 0), Number(c.steps || 10),
    c.button || 'middle', Number(c.stepDelay ?? 0.06), Boolean(c.ctrl)));
  const pv = pivot || {};
  const llh = pv.terrain || pv.ellipsoid || pv.pickPosition || null;
  if (llh) {
    res.pivot_used = llh;
    res.pivot_proj_after_end = await side.project(llh);
  }
  const samples = [];
  const t0 = Date.now();
  for (const t of [0.3, 0.8, 1.5, 2.5]) {
    while ((Date.now() - t0) / 1000 < t) await side.tab.pump(0.05);
    samples.push({ t, pose: await side.pose() });
  }
  res.after_mouseup = samples;
  if (llh) res.pivot_proj_final = await side.project(llh);
  return res;
}

const num = (v, d = 2) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : String(v));

export async function record(kind, url, poseName, cases, outPath) {
  const terrain = url.includes('terrain=1');
  await ensureChrome();
  const tab = await openTab(url);
  const results = { kind, url, pose: POSES[poseName], cases: [], reset_poses: [] };
  try {
    results.ready = await waitReady(tab, kind, terrain);
    if (!results.ready) {
      throw new Error(`${kind} 页面未就绪（${kind === 'cesium' ? '__refReady' : '__DEMO_OK'} 超时）：${url}`);
    }
    const side = new Side(kind, tab);
    const vp = (await tab.js('({w: innerWidth, h: innerHeight})')) || { w: 1600, h: 1000 };
    results.viewport = vp;
    results.ctrl = await tab.js('window.__ctrl ? window.__ctrl() : null');
    for (let idx = 0; idx < cases.length; idx++) {
      const reset = await side.setPose(POSES[poseName]);
      results.reset_poses.push(reset);
      if (!reset || typeof reset.pitch !== 'number') {
        throw new Error(`${kind} setView 后位姿不可用：${JSON.stringify(reset)}（页面是否仍在加载/已报错？）`);
      }
      await tab.keepAlive();
      const r = await runCase(side, cases[idx].name, cases[idx], vp, idx);
      results.cases.push(r);
      if (!r.before || typeof r.before.pitch !== 'number') {
        r.error = `位姿不可用 ${JSON.stringify(r.before)}`;
        console.log(`[${kind}/${poseName}] ${r.case}: ${r.error}`);
        continue;
      }
      const last = r.steps.length ? (r.steps[r.steps.length - 1].pose || r.before) : r.before;
      const fin = r.after_mouseup[r.after_mouseup.length - 1].pose || r.before;
      console.log(`[${kind}/${poseName}] ${r.case}: before pitch=${num(r.before.pitch)} h=${num(r.before.height, 0)}` +
        ` → end pitch=${num(last.pitch)} h=${num(last.height, 0)} heading=${num(last.heading)}` +
        ` | final(+2.5s) pitch=${num(fin.pitch)} h=${num(fin.height, 0)} | ptr=${r.press_to_release_ms}ms`);
    }
  } catch (e) {
    results.error = String(e && e.message || e).slice(0, 400);
    console.error('ERROR:', results.error);
  } finally {
    try { tab.ws.close(); } catch { /* 已关闭 */ }
  }
  writeFileSync(outPath, JSON.stringify(results, null, 1));
  console.log('写入', outPath);
  return results;
}

// 仅直接执行时关闭浏览器；被 run.mjs 调用（import）时由 run.mjs 统一收尾。
if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [kind, url, poseName, casesPath, outPath] = process.argv.slice(2);
  if (!kind || !url || !poseName || !casesPath || !outPath) {
    console.error('用法: node dragtest.mjs <cesium|engine> <url> <pose> <cases.json> <out.json>');
    process.exit(2);
  }
  const cases = JSON.parse(readFileSync(casesPath, 'utf8'));
  record(kind, url, poseName, cases, outPath).then(async () => { await closeBrowser(); });
}
