// run.mjs — 「对照 CesiumJS」回归一键编排。
//
// 用法：node scripts/cesium-parity/run.mjs [--groups camera,ctrl] [--engine http://localhost:3010]
//        [--skip-cesium] [--skip-engine] [--out .omc/parity/<ts>]
// 组：
//   camera  中键 down/up/right 80 px、down/right 300 px、左键 80 px × 机位 P3/P8/P6/P7（无地形，严格口径）
//   flick   快速甩动 flick_down40 / flick_right40 @P3（惯性；flick_right 只作 INFO）
//   ctrl    Ctrl+左键 / Ctrl+右键 = tilt @P3
//   terrain 开地形 P3/P6（Cesium ArcGIS vs 引擎 14_terrain.html?terrain=arcgis，同一 DEM；中键角度放宽口径）
//   left    左键 spin3D→pan3D：cases_left.json（down/up/right/left/diag 80 px、down 300 px、flick_down40）
//           × P6/P7，椭球（严格）+ 地形（同一 DEM）；compare 对左键 case 加「每步星下点位移比值」判据
//   underwater 地下 / 水下拖拽：cases_underwater.json（左键 down80/right80/down300、中键 down80/right80）
//           × UG（宜昌地形下 ~400 m：参照页 ?terrain=1&collision=0，引擎 14_terrain.html?terrain=arcgis）
//           / U5（海面下 5 m：参照页 ?terrain=0&collision=0，引擎 01_imagery.html）。Cesium 侧须关碰撞检测
//           （默认 true 会把地下相机抬到地表 +1 m）。compare --underground：角度 0.05°、高度 max(3%, 2 m)、
//           左键按位移矢量比较。两侧先录一个「8 px 左拖」warmup（见 UNDERGROUND_WARMUP）。
//   wheel   滚轮锚点 @P6 地形（wheeltest.mjs）：光标停在倾斜地形处连发 3 档 mouseWheel，锚点投影漂移
//           引擎 ≤ max(Cesium + 2 px, 3 px)，并报告 pickGlobe 口径相对真·射线∩地形的水平差
//   shots   并排截图 P1–P5（只截图，目视；见 side_by_side.mjs）
// 流程：静态托管本目录（cesium_input.html）→ 探测引擎 URL → 两侧录制 → compare → report.json；退出码 全 PASS ? 0 : 1。
// 甩动规则：某侧 press_to_release_ms ≥ 400（Cesium 同款惯性门槛）→ 该组重跑一次，以 <400 ms 的那次为准。
// 地形 DEM：引擎侧一律 `14_terrain.html?terrain=arcgis`（ArcGIS World Elevation3D，与参照页同源）——
// terrain_hubei 在 P6（宜昌山区）落在 N30E110 数据洞里（高 64 m vs 真地形 ~470 m），左键 pan 步长 ∝ 相机到
// 按下点的距离 / |P₀|，DEM 不同无从对比。

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { compare } from './compare.mjs';
import { closeBrowser, ensureChrome } from './cdp.mjs';
import { record } from './dragtest.mjs';
import { sideBySide } from './side_by_side.mjs';
import { startStaticServer } from './serve.mjs';
import { compareWheel, recordWheel } from './wheeltest.mjs';

const HERE = resolve(import.meta.dirname || new URL('.', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const INFO_DEFAULT = ['mid_right300', 'flick_right40'];
/** 引擎地形页（与参照页同一 DEM：ArcGIS World Elevation3D，见文件头「地形 DEM」）。 */
const TERRAIN_PAGE = '14_terrain.html?terrain=arcgis';

function parseArgs(argv) {
  const a = { groups: 'camera,ctrl', engine: 'http://localhost:3010', skipCesium: false, skipEngine: false, out: null };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    if (k === '--groups') a.groups = argv[++i];
    else if (k === '--engine') a.engine = argv[++i].replace(/\/$/, '');
    else if (k === '--skip-cesium') a.skipCesium = true;
    else if (k === '--skip-engine') a.skipEngine = true;
    else if (k === '--out') a.out = argv[++i];
  }
  a.groupList = a.groups.split(',').map((s) => s.trim()).filter(Boolean);
  return a;
}

const stamp = () => {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
};

async function probeEngine(url) {
  try {
    const r = await fetch(`${url}/examples/01_imagery.html`, { signal: AbortSignal.timeout(5000) });
    return r.ok;
  } catch {
    return false;
  }
}

const loadCases = (name) => JSON.parse(readFileSync(resolve(HERE, name), 'utf8'));
/**
 * 地形组的热身：相机跳到机位后地形 LOD 要 ~1 s 才收敛（引擎 sampleHeight 在 P6 实测 0.14 s 633 m →
 * 0.33 s 475 m），首个 case 的按下点 P₀ 若落在粗层上，pan 步长随 |P₀| 偏 6%+。两侧都先录一个零步按压
 * （只等 2.5 s 的 after 采样），对比时剔除。
 */
const WARMUP_CASE = { name: 'warmup', dx: 0, dy: 0, steps: 0, button: 'left' };
/**
 * 地下组的热身：8 px 左拖（相机真的动一下）。Cesium 的 scene._globeHeight（strafe 力臂 = |globeHeight − 高度|）
 * 只在相机变化 / 含该点的瓦片被渲染时刷新——相机跳到地下机位后 LOD 还粗时缓存着 738 m（真值 211 m，2026-12-03
 * 实测），不动相机的零步 warmup 不会触发刷新，首个 case 的力臂就错 6 倍（+31 m vs +6 m）。动一下相机 → 下一
 * 个 case 的 setPose 再触发刷新 → 用收敛后的 LOD；引擎侧同样留足 LOD 收敛时间。
 */
const UNDERGROUND_WARMUP = { name: 'warmup', dx: 0, dy: 8, steps: 1, button: 'left' };
const readRecord = (path, stripWarmup) => {
  const rec = JSON.parse(readFileSync(path, 'utf8'));
  if (stripWarmup && rec.cases && rec.cases[0] && rec.cases[0].case === WARMUP_CASE.name) rec.cases.shift();
  return rec;
};

async function recordBoth(ctx, groupName, pose, casesFile, { terrain = false, enginePage = '01_imagery.html', collisionOff = false, warmup = null, underground = false } = {}) {
  const cases = loadCases(casesFile);
  const list = warmup ? [warmup, ...cases] : cases;
  const tag = `${groupName}_${pose}`;
  const cesiumUrl = `${ctx.refUrl}/cesium_input.html?terrain=${terrain ? 1 : 0}${collisionOff ? '&collision=0' : ''}`;
  const engineUrl = `${ctx.args.engine}/examples/${enginePage}`;
  const cPath = resolve(ctx.out, `cesium_${tag}.json`);
  const ePath = resolve(ctx.out, `engine_${tag}.json`);
  const strip = Boolean(warmup);
  if (!ctx.args.skipCesium) await record('cesium', cesiumUrl, pose, list, cPath);
  if (!ctx.args.skipEngine) await record('engine', engineUrl, pose, list, ePath);
  if (!existsSync(cPath) || !existsSync(ePath)) return { group: tag, verdict: 'SKIP', rows: [], note: '缺一侧录制（--skip-* 或录制失败）' };
  const cs = readRecord(cPath, strip);
  const en = readRecord(ePath, strip);
  if (cs.error || en.error) {
    return { group: tag, verdict: 'FAIL', rows: [], note: `录制出错 — Cesium: ${cs.error || '-'} | 引擎: ${en.error || '-'}（页面是否就绪？录制期间是否动过鼠标？）` };
  }
  // 甩动规则：任一侧合格甩动按住 ≥400 ms → 整组重录一次
  const flickCases = cases.filter((c) => (c.stepDelay ?? 0.06) <= 0.02);
  if (flickCases.length) {
    const slow = (rec) => rec.cases.some((rc) => flickCases.some((fc) => fc.name === rc.case) && rc.press_to_release_ms >= 400);
    if (slow(cs) || slow(en)) {
      console.log(`[${tag}] 检测到按住 ≥400 ms 的甩动样本，重录该组一次`);
      if (!ctx.args.skipCesium) await record('cesium', cesiumUrl, pose, list, cPath);
      if (!ctx.args.skipEngine) await record('engine', engineUrl, pose, list, ePath);
    }
  }
  const { rows, ok } = compare(readRecord(cPath, strip), readRecord(ePath, strip), {
    terrain, underground, infoCases: INFO_DEFAULT, leftCases: cases.filter((c) => c.button === 'left').map((c) => c.name),
  });
  for (const r of rows) console.log(`[${r.verdict}] ${tag}/${r.case}: ${r.note}`);
  return { group: tag, verdict: ok ? 'PASS' : 'FAIL', rows };
}

/** 滚轮锚点组：两侧各录 3 档，compareWheel。 */
async function recordWheelBoth(ctx, pose = 'P6') {
  const tag = `wheel_${pose}`;
  const cPath = resolve(ctx.out, `cesium_${tag}.json`);
  const ePath = resolve(ctx.out, `engine_${tag}.json`);
  if (!ctx.args.skipCesium) await recordWheel('cesium', `${ctx.refUrl}/cesium_input.html?terrain=1`, pose, cPath);
  if (!ctx.args.skipEngine) await recordWheel('engine', `${ctx.args.engine}/examples/${TERRAIN_PAGE}`, pose, ePath);
  if (!existsSync(cPath) || !existsSync(ePath)) return { group: tag, verdict: 'SKIP', rows: [], note: '缺一侧录制（--skip-* 或录制失败）' };
  const { rows, ok } = compareWheel(JSON.parse(readFileSync(cPath, 'utf8')), JSON.parse(readFileSync(ePath, 'utf8')));
  for (const r of rows) console.log(`[${r.verdict}] ${tag}/${r.case}: ${r.note}`);
  return { group: tag, verdict: ok ? 'PASS' : 'FAIL', rows };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const out = resolve(args.out || `.omc/parity/${stamp()}`);
  mkdirSync(out, { recursive: true });
  const server = await startStaticServer(HERE);
  const ctx = { args, out, refUrl: server.url };
  const report = { started: new Date().toISOString(), groups: args.groupList, engine: args.engine, results: [] };
  let exitCode = 0;
  try {
    if (!args.skipEngine && !(await probeEngine(args.engine))) {
      throw new Error(`引擎示例服务器不可达：${args.engine}（先 npx vite --port 3010 --strictPort，或用 --engine 指定）`);
    }
    await ensureChrome();
    for (const g of args.groupList) {
      console.log(`\n==== 组 ${g} ====`);
      if (g === 'camera') for (const pose of ['P3', 'P8', 'P6', 'P7']) report.results.push(await recordBoth(ctx, g, pose, 'cases.json'));
      else if (g === 'flick') report.results.push(await recordBoth(ctx, g, 'P3', 'cases_flick.json'));
      else if (g === 'ctrl') report.results.push(await recordBoth(ctx, g, 'P3', 'cases_ctrl.json'));
      else if (g === 'terrain') for (const pose of ['P3', 'P6']) report.results.push(await recordBoth(ctx, g, pose, 'cases.json', { terrain: true, enginePage: TERRAIN_PAGE, warmup: WARMUP_CASE }));
      else if (g === 'left') {
        // 椭球（严格）：P6/P7；地形（同一 DEM）：P6/P7。组名 left_terrain_* / left_* 即输出文件前缀。
        for (const pose of ['P6', 'P7']) report.results.push(await recordBoth(ctx, 'left_terrain', pose, 'cases_left.json', { terrain: true, enginePage: TERRAIN_PAGE, warmup: WARMUP_CASE }));
        for (const pose of ['P6', 'P7']) report.results.push(await recordBoth(ctx, 'left', pose, 'cases_left.json'));
      }
      else if (g === 'underwater') {
        // UG：两侧同一 ArcGIS DEM，相机在地形下；U5：无地形，相机在海面下。参照页都关碰撞检测。
        report.results.push(await recordBoth(ctx, g, 'UG', 'cases_underwater.json', { terrain: true, enginePage: TERRAIN_PAGE, collisionOff: true, warmup: UNDERGROUND_WARMUP, underground: true }));
        report.results.push(await recordBoth(ctx, g, 'U5', 'cases_underwater.json', { collisionOff: true, warmup: UNDERGROUND_WARMUP, underground: true }));
      }
      else if (g === 'wheel') report.results.push(await recordWheelBoth(ctx, 'P6'));
      else if (g === 'shots') report.results.push({ group: 'shots', verdict: 'INFO', note: await sideBySide({ refUrl: `${server.url}/cesium_input.html?terrain=1`, engineUrl: `${args.engine}/examples/14_terrain.html`, outDir: resolve(out, 'side_by_side') }) });
      else report.results.push({ group: g, verdict: 'FAIL', note: `未知组 ${g}` });
    }
  } catch (e) {
    report.error = String(e && e.message || e);
    console.error('ERROR:', report.error);
    exitCode = 1;
  } finally {
    await closeBrowser();
    await server.close();
  }
  console.log('\n==== 汇总 ====');
  for (const r of report.results) {
    const strict = r.rows ? r.rows.filter((x) => x.verdict !== 'INFO') : [];
    const pass = strict.filter((x) => x.verdict === 'PASS').length;
    console.log(`${r.verdict.padEnd(4)} ${r.group}${r.rows ? ` (${pass}/${strict.length})` : ''}${r.note ? ' — ' + r.note : ''}`);
    if (r.verdict === 'FAIL') exitCode = 1;
  }
  report.exitCode = exitCode;
  writeFileSync(resolve(out, 'report.json'), JSON.stringify(report, null, 1));
  console.log(`报告：${resolve(out, 'report.json')}`);
  process.exit(exitCode);
}

main();
