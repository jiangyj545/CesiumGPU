// side_by_side.mjs — 并排截图：同一机位分别在 CesiumJS 参照页与引擎页 setView，各截一张，供目视对照
// （地形 / 影像流送、贴地、光照、大气等「看图」项；不做像素判定）。机位来自 2026-11-28 的 CesiumJS 并排评估。
//
// 用法：node scripts/cesium-parity/side_by_side.mjs [--ref <url>] [--engine <url>] [--out .omc/parity/<ts>/side_by_side]
// 输出：<out>/<pose>_cesium.png、<pose>_engine.png、index.md（配对清单）。
// 坑：两边先后跑、别抢外网；Cesium 等 globe.tilesLoaded，引擎等 __DEMO_OK + 每机位再等流送；有头 Chrome 勿动鼠标。

import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { closeBrowser, ensureChrome, openTab, sleep } from './cdp.mjs';

export const POSES = {
  P1_shennongjia: { lon: 110.9, lat: 32.099, height: 23977, heading: 206.1, pitch: -25.6 },
  P2_60km: { lon: 110.6, lat: 30.4, height: 60000, heading: 40, pitch: -45 },
  P3_low_mid: { lon: 110.95, lat: 30.45, height: 14000, heading: 22, pitch: -28 },
  P4_hole: { lon: 110.62, lat: 30.68, height: 22000, heading: 0, pitch: -60 },
  P5_polygon: { lon: 112.5, lat: 30.55, height: 9000, heading: 0, pitch: -50 },
};

const ENGINE_SET_POSE = `((p) => { const v = window.viewer; const c = v.scene.camera; if (c.cancelFlight) c.cancelFlight();
  c.setView({ destination: { lon: p.lon, lat: p.lat, height: p.height },
              orientation: { heading: p.heading * Math.PI / 180, pitch: p.pitch * Math.PI / 180, roll: 0 } }); return true; })(__P__)`;

// 等引擎首屏/换机位后瓦片稳下来（替代固定 sleep）。超时沿用原固定等待的时长：
// 首屏 15000 ms、每个机位 8000 ms（原来是死等这么久，现在通常提前返回；到点不抛错，只是不再等）。
// 超时上限由调用方传入 timeoutMs（毫秒）。
function engineWaitReadyExpr(timeoutMs) {
  return `(async () => {
  const s = window.viewer && window.viewer.scene;
  if (!s || typeof s.whenReady !== 'function') return null;
  const r = await s.whenReady({ timeoutMs: ${Number(timeoutMs)}, includeTerrain: true, includeTilesets: true });
  return { ready: r.ready, timedOut: r.timedOut, stalled: r.stalled, pendingTiles: r.pendingTiles, waitedMs: r.waitedMs };
})()`;
}

async function waitEngineReady(tab, label, timeoutMs) {
  const r = await tab.js(engineWaitReadyExpr(timeoutMs), true);
  if (r === null) {
    console.warn(`[engine] ${label}: scene.whenReady 不可用（旧引擎？），未等待画面稳定`);
  } else if (!r.ready) {
    console.warn(`[engine] ${label}: 就绪未达成`, JSON.stringify(r));
  }
  return r;
}

async function shootSide(kind, url, outDir) {
  const tab = await openTab(url);
  const files = [];
  try {
    if (kind === 'cesium') {
      if (!(await tab.waitJs('window.__refReady === true', 90))) throw new Error('cesium 参照页未就绪');
      await tab.waitJs('window.__tilesLoaded() === true', 120);
    } else {
      if (!(await tab.waitJs('window.__DEMO_OK === true', 75))) throw new Error('引擎页未就绪（__DEMO_OK）');
      await waitEngineReady(tab, '首屏', 15000); // 地形/影像首轮流送（原固定等 15 s；按需渲染下 whenReady 会自己泵帧）
    }
    for (const [name, p] of Object.entries(POSES)) {
      await tab.keepAlive();
      if (kind === 'cesium') {
        await tab.js(`((p) => window.__setPose(p))(${JSON.stringify(p)})`);
        await tab.waitJs('window.__tilesLoaded() === true', 120);
        await sleep(2000);
      } else {
        await tab.js(ENGINE_SET_POSE.replace('__P__', JSON.stringify(p)));
        await waitEngineReady(tab, name, 8000); // 流送（原固定等 8 s：就绪信号通常提前返回）
      }
      const file = resolve(outDir, `${name}_${kind}.png`);
      await tab.screenshot(file);
      files.push(file);
      console.log(`[${kind}] ${name} → ${file}`);
    }
  } finally {
    try { tab.ws.close(); } catch { /* 已关闭 */ }
  }
  return files;
}

export async function sideBySide({ refUrl, engineUrl, outDir }) {
  mkdirSync(outDir, { recursive: true });
  await ensureChrome();
  const cesium = await shootSide('cesium', refUrl, outDir); // 两边先后跑，别抢外网
  const engine = await shootSide('engine', engineUrl, outDir);
  const lines = ['# 并排截图（CesiumJS 参照 vs 引擎）', '', `生成：${new Date().toISOString()}`, '', '| 机位 | Cesium | 引擎 |', '|---|---|---|'];
  for (const name of Object.keys(POSES)) lines.push(`| ${name} | ${name}_cesium.png | ${name}_engine.png |`);
  lines.push('', '目视项：地形/影像流送停稳后的清晰度、贴地图元是否被地形盖住、光照/大气观感、地平线。', '差异归因口径见 docs/ 与 .omc 记忆（2026-11-28 评估）：影像层级、fov、流送停稳是三处常见偏置。');
  writeFileSync(resolve(outDir, 'index.md'), lines.join('\n'));
  return `${cesium.length + engine.length} 张 → ${outDir}`;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const argv = process.argv.slice(2);
  const get = (k, d) => (argv.includes(k) ? argv[argv.indexOf(k) + 1] : d);
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  const out = get('--out', `.omc/parity/${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}/side_by_side`);
  const note = await sideBySide({
    refUrl: get('--ref', 'http://127.0.0.1:9831/cesium_input.html?terrain=1'),
    engineUrl: get('--engine', 'http://localhost:3010/examples/14_terrain.html'),
    outDir: resolve(out),
  });
  console.log(note);
  await closeBrowser();
}
