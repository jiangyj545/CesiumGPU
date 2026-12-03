// wheeltest.mjs — 滚轮锚点实测（对照 CesiumJS ScreenSpaceCameraController.handleZoom 的 _zoomWorldPosition，SSC 627-664）：
// 光标停在倾斜地形处不动，连发 3 档 mouseWheel（deltaY −100 = 拉近），每档后把锚点世界坐标投影回屏幕，量像素漂移
// （锚点锚得住 = 漂移 ≈ 0）。两侧锚点口径：
//   Cesium：scene.pickPosition(cursor)（深度拾取）投影 SceneTransforms.worldToWindowCoordinates
//   引擎：camera.wheelAnchor(ndc)（= Viewer 滚轮实际用的锚点：有地形层 = pickTerrainOnRay 解析「射线 ∩ 地形」）
//         投影 camera.viewProjectionMatrix.values（列主序）
// 同时输出「pickGlobe 口径」（h=0 求交再贴地形高）与真拾取在该像素的水平差（m）——旧锚点在倾斜地形处偏离
// 光标视线的证据；以及每档的高度变化（两侧缩放距离度量不同：Cesium zoomRate×比例，引擎 exp(delta)——只报告）。
//
// 用法：node scripts/cesium-parity/wheeltest.mjs <cesium|engine> <url> <pose> <out.json>
// 输出 JSON：{kind,url,pose,viewport,cursor,ready,anchor:{lon,lat,height},anchorProj0,anchorOnRay,horizontalDiffM,
//   pickGlobeEquiv:{lon,lat,height},notches:[{i,pose,anchorProj,driftPx}],error?}

import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { closeBrowser, ensureChrome, openTab, sleep } from './cdp.mjs';
import { CESIUM_POSE_JS, CESIUM_SET_POSE_JS, ENGINE_POSE_JS, ENGINE_SET_POSE_JS, POSES } from './dragtest.mjs';

const fill = (tpl, obj) => tpl.replace('__P__', JSON.stringify(obj));

// WGS84 逆解 + 投影 + 两种拾取（Cesium）。__P__ = {x, y} 窗口像素。
export const CESIUM_WHEEL_JS = `((p) => {
  const v = window.viewer, s = v.scene, c = v.camera, D = 180 / Math.PI;
  const cw = s.canvas.clientWidth, ch = s.canvas.clientHeight;
  const w = new Cesium.Cartesian2(p.x, p.y);
  const depth = s.pickPositionSupported ? s.pickPosition(w) : undefined;
  const ell = c.pickEllipsoid(w, s.globe.ellipsoid);
  const toDeg = (q) => { if (!q) return null; const g = Cesium.Cartographic.fromCartesian(q); return { lon: g.longitude * D, lat: g.latitude * D, height: g.height }; };
  const proj = (q) => { if (!q) return null; const r = Cesium.SceneTransforms.worldToWindowCoordinates(s, q); return r ? { x: r.x, y: r.y } : null; };
  // pickGlobe 等价：椭球交点的经纬处贴到地形高
  let equiv = null, diff = null;
  if (ell) {
    const g = Cesium.Cartographic.fromCartesian(ell);
    const h = s.globe.getHeight(Cesium.Cartographic.clone(g));
    equiv = { lon: g.longitude * D, lat: g.latitude * D, height: h };
    if (depth && h !== undefined && h !== null) {
      const pe = Cesium.Cartesian3.fromRadians(g.longitude, g.latitude, h);
      const enu = Cesium.Transforms.eastNorthUpToFixedFrame(depth, s.globe.ellipsoid);
      const inv = Cesium.Matrix4.inverseTransformation(enu, new Cesium.Matrix4());
      const local = Cesium.Matrix4.multiplyByPoint(inv, pe, new Cesium.Cartesian3());
      diff = { east: local.x, north: local.y, up: local.z, horizontal: Math.hypot(local.x, local.y) };
    }
  }
  return { cw, ch, anchor: toDeg(depth), anchorProj: proj(depth), pickGlobeEquiv: equiv, horizontalDiff: diff,
           pickPositionSupported: !!s.pickPositionSupported, tilesLoaded: s.globe.tilesLoaded };
})(__P__)`;

// 引擎：__P__ = {x, y} 窗口像素。
export const ENGINE_WHEEL_JS = `((p) => {
  const v = window.viewer, s = v.scene, c = s.camera;
  const a = 6378137.0, f = 1 / 298.257223563, e2 = f * (2 - f), D = 180 / Math.PI;
  const cw = v.canvas.clientWidth, ch = v.canvas.clientHeight;
  const toDeg = (q) => { if (!q) return null; const X = q.x * a, Y = q.y * a, Z = q.z * a; const lo = Math.atan2(Y, X), hy = Math.hypot(X, Y);
    let la = Math.atan2(Z, hy * (1 - e2)), h = 0, N = a; for (let i = 0; i < 8; i++) { const sl = Math.sin(la); N = a / Math.sqrt(1 - e2 * sl * sl); h = hy / Math.cos(la) - N; la = Math.atan2(Z, hy * (1 - e2 * N / (N + h))); }
    return { lon: lo * D, lat: la * D, height: h, latRad: la, lonRad: lo }; };
  const M = c.viewProjectionMatrix.values;
  const project = (q) => { const cx = M[0] * q.x + M[4] * q.y + M[8] * q.z + M[12]; const cy = M[1] * q.x + M[5] * q.y + M[9] * q.z + M[13]; const cww = M[3] * q.x + M[7] * q.y + M[11] * q.z + M[15];
    if (!(cww > 0)) return null; return { x: (cx / cww + 1) / 2 * cw, y: (1 - cy / cww) / 2 * ch }; };
  const ndc = { x: (p.x / cw) * 2 - 1, y: 1 - (p.y / ch) * 2 };
  const onRay = c.pickTerrainOnRay(ndc.x, ndc.y), globe = c.pickGlobe(ndc.x, ndc.y), anchor = c.wheelAnchor(ndc.x, ndc.y);
  let diff = null, onRayFlag = null;
  if (onRay && globe) {
    const o = toDeg(onRay), d = { x: globe.x - onRay.x, y: globe.y - onRay.y, z: globe.z - onRay.z };
    const E = { x: -Math.sin(o.lonRad), y: Math.cos(o.lonRad), z: 0 };
    const Nv = { x: -Math.sin(o.latRad) * Math.cos(o.lonRad), y: -Math.sin(o.latRad) * Math.sin(o.lonRad), z: Math.cos(o.latRad) };
    const U = { x: Math.cos(o.latRad) * Math.cos(o.lonRad), y: Math.cos(o.latRad) * Math.sin(o.lonRad), z: Math.sin(o.latRad) };
    diff = { east: (d.x * E.x + d.y * E.y + d.z * E.z) * a, north: (d.x * Nv.x + d.y * Nv.y + d.z * Nv.z) * a, up: (d.x * U.x + d.y * U.y + d.z * U.z) * a };
    diff.horizontal = Math.hypot(diff.east, diff.north);
  }
  if (anchor && onRay) onRayFlag = Math.hypot(anchor.x - onRay.x, anchor.y - onRay.y, anchor.z - onRay.z) * a < 0.01;
  return { cw, ch, anchor: toDeg(anchor), anchorProj: anchor ? project(anchor) : null, onRay: toDeg(onRay), pickGlobeEquiv: toDeg(globe),
           horizontalDiff: diff, anchorOnRay: onRayFlag, hasTerrain: !!(s.globe && s.globe.terrainLayer) };
})(__P__)`;

async function waitReady(tab, kind, terrain) {
  if (kind === 'cesium') {
    const ok = await tab.waitJs('window.__refReady === true', 90);
    const err = await tab.js('window.__refError');
    if (err) throw new Error(`cesium init failed: ${String(err).slice(0, 200)}`);
    if (terrain) await tab.waitJs('window.__tilesLoaded() === true', 90);
    else await sleep(2500);
    return ok;
  }
  const ok = await tab.waitJs('window.__DEMO_OK === true', 75);
  await sleep(3000);
  return ok;
}

/**
 * 录一侧：机位 → 等 LOD → 拾锚点并投影 → 3 档滚轮（光标不动）→ 每档后投影锚点。
 * @param notches 档数（缺省 3）；每档 deltaY −100，档间等 settleS 秒（缺省 1.5：两侧缩放惯性都收敛）
 */
export async function recordWheel(kind, url, poseName, outPath, { notches = 3, deltaY = -100, settleS = 1.5, cursorAt = [0.5, 0.55] } = {}) {
  const terrain = kind === 'cesium' ? url.includes('terrain=1') : url.includes('terrain=');
  await ensureChrome();
  const tab = await openTab(url);
  const results = { kind, url, pose: POSES[poseName], notches: [], ready: false };
  const setPoseJs = kind === 'cesium' ? CESIUM_SET_POSE_JS : ENGINE_SET_POSE_JS;
  const poseJs = kind === 'cesium' ? CESIUM_POSE_JS : ENGINE_POSE_JS;
  const wheelJs = kind === 'cesium' ? CESIUM_WHEEL_JS : ENGINE_WHEEL_JS;
  try {
    results.ready = await waitReady(tab, kind, terrain);
    if (!results.ready) throw new Error(`${kind} 页面未就绪：${url}`);
    await tab.js(fill(setPoseJs, POSES[poseName]));
    await sleep(400);
    await tab.keepAlive();
    // 地形 LOD 收敛（引擎 sampleHeight 在 P6 实测 ~1 s 才稳定；Cesium 瓦片流送同理）
    for (let i = 0; i < 3; i++) { await tab.pump(1.0); await tab.keepAlive(); }
    const vp = (await tab.js('({w: innerWidth, h: innerHeight})')) || { w: 1600, h: 1000 };
    results.viewport = vp;
    const cursor = { x: Math.round(vp.w * cursorAt[0]), y: Math.round(vp.h * cursorAt[1]) };
    results.cursor = cursor;
    await tab.call('Input.dispatchMouseEvent', { type: 'mouseMoved', x: cursor.x, y: cursor.y, button: 'none', buttons: 0 });
    await sleep(50);
    const pick0 = await tab.js(fill(wheelJs, cursor));
    if (!pick0 || pick0.__exception) throw new Error(`${kind} 锚点拾取失败 ${JSON.stringify(pick0)}`);
    Object.assign(results, { anchor: pick0.anchor, anchorProj0: pick0.anchorProj, anchorOnRay: pick0.anchorOnRay, hasTerrain: pick0.hasTerrain,
      onRay: pick0.onRay, pickGlobeEquiv: pick0.pickGlobeEquiv, horizontalDiff: pick0.horizontalDiff, pickPositionSupported: pick0.pickPositionSupported,
      canvas: { w: pick0.cw, h: pick0.ch } });
    if (!results.anchor) throw new Error(`${kind} 光标 ${JSON.stringify(cursor)} 处拾不到锚点（天空？）`);
    const before = await tab.js(poseJs);
    results.before = before;
    for (let i = 1; i <= notches; i++) {
      await tab.call('Input.dispatchMouseEvent', { type: 'mouseWheel', x: cursor.x, y: cursor.y, deltaX: 0, deltaY });
      await tab.pump(settleS);
      await tab.keepAlive();
      const r = await tab.js(fill(wheelJs, cursor));
      const pose = await tab.js(poseJs);
      const drift = r && r.anchorProj && results.anchorProj0 ? Math.hypot(r.anchorProj.x - results.anchorProj0.x, r.anchorProj.y - results.anchorProj0.y) : null;
      results.notches.push({ i, deltaY, pose, anchorProj: r ? r.anchorProj : null, driftPx: drift, anchorNow: r ? r.anchor : null });
      console.log(`[${kind}/${poseName}] 档 ${i}: 高度 ${before.height.toFixed(0)}→${pose.height.toFixed(0)} (Δ${(pose.height - before.height).toFixed(1)}) pitch ${pose.pitch.toFixed(2)} | 锚点漂移 ${drift === null ? 'n/a' : drift.toFixed(2)} px`);
    }
  } catch (e) {
    results.error = String(e && e.message || e).slice(0, 400);
    console.error('ERROR:', results.error);
  } finally {
    try { tab.ws.close(); } catch { /* 已关闭 */ }
  }
  if (outPath) {
    writeFileSync(outPath, JSON.stringify(results, null, 1));
    console.log('写入', outPath);
  }
  return results;
}

const num = (v, d = 1) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : String(v));
const llh = (p) => (p ? `(${p.lon.toFixed(5)},${p.lat.toFixed(5)},${num(p.height, 0)})` : '∅');

/**
 * 对比两侧滚轮录制：引擎每档锚点漂移 ≤ max(Cesium 漂移 + 2 px, 3 px)，且引擎锚点在射线 ∩ 地形上；水平差只报告。
 * @returns {{rows: Array<{case:string,verdict:string,note:string}>, ok: boolean}}
 */
export function compareWheel(cs, en) {
  const rows = [];
  let ok = true;
  if (cs.error || en.error) {
    return { ok: false, rows: [{ case: 'wheel', verdict: 'FAIL', note: `录制出错 — Cesium: ${cs.error || '-'} | 引擎: ${en.error || '-'}` }] };
  }
  const n = Math.min(cs.notches.length, en.notches.length);
  const hd = (r) => (r.horizontalDiff ? r.horizontalDiff.horizontal : NaN);
  for (let i = 0; i < n; i++) {
    const c = cs.notches[i], e = en.notches[i];
    const limit = Math.max((c.driftPx || 0) + 2, 3);
    const pass = e.driftPx !== null && e.driftPx <= limit && en.anchorOnRay !== false;
    const dc = c.pose.height - cs.before.height, de = e.pose.height - en.before.height;
    const note = `锚点 C${llh(cs.anchor)} E${llh(en.anchor)} | 累计漂移 C ${num(c.driftPx, 2)} / E ${num(e.driftPx, 2)} px（限 ${limit.toFixed(1)}）`
      + ` | 累计高度 C ${cs.before.height.toFixed(0)}→${c.pose.height.toFixed(0)} E ${en.before.height.toFixed(0)}→${e.pose.height.toFixed(0)}（Δ ${dc.toFixed(0)} vs ${de.toFixed(0)}）`
      + ` | pickGlobe 口径偏离真拾取：C ${num(hd(cs), 0)} m E ${num(hd(en), 0)} m`;
    rows.push({ case: `wheel_notch${i + 1}`, verdict: pass ? 'PASS' : 'FAIL', note });
    ok = ok && pass;
  }
  if (en.anchorOnRay === false) rows.push({ case: 'wheel_anchor_on_ray', verdict: 'FAIL', note: '引擎锚点不在光标视线 ∩ 地形上' });
  if (!n) { rows.push({ case: 'wheel', verdict: 'FAIL', note: '没有可比的档' }); ok = false; }
  return { rows, ok };
}

// 仅直接执行时关闭浏览器；被 run.mjs 调用（import）时由 run.mjs 统一收尾。
if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [kind, url, poseName, outPath] = process.argv.slice(2);
  if (!kind || !url || !poseName || !outPath) {
    console.error('用法: node wheeltest.mjs <cesium|engine> <url> <pose> <out.json>');
    process.exit(2);
  }
  recordWheel(kind, url, poseName, outPath).then(async () => { await closeBrowser(); });
}
