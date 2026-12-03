// run.mjs — 「对照 CesiumJS」回归一键编排。
//
// 用法：node scripts/cesium-parity/run.mjs [--groups camera,ctrl] [--engine http://localhost:3010]
//        [--skip-cesium] [--skip-engine] [--out .omc/parity/<ts>]
// 组：
//   camera  中键 down/up/right 80 px、down/right 300 px、左键 80 px × 机位 P3/P8/P6/P7（无地形，严格口径）
//   flick   快速甩动 flick_down40 / flick_right40 @P3（惯性；flick_right 只作 INFO）
//   ctrl    Ctrl+左键 / Ctrl+右键 = tilt @P3
//   terrain 开地形 P3/P6（Cesium ArcGIS vs 引擎 14_terrain.html，DEM 不同 → 放宽口径）
//   shots   并排截图 P1–P5（只截图，目视；见 side_by_side.mjs）
// 流程：静态托管本目录（cesium_input.html）→ 探测引擎 URL → 两侧录制 → compare → report.json；退出码 全 PASS ? 0 : 1。
// 甩动规则：某侧 press_to_release_ms ≥ 400（Cesium 同款惯性门槛）→ 该组重跑一次，以 <400 ms 的那次为准。

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { compare } from './compare.mjs';
import { closeBrowser, ensureChrome } from './cdp.mjs';
import { record } from './dragtest.mjs';
import { sideBySide } from './side_by_side.mjs';
import { startStaticServer } from './serve.mjs';

const HERE = resolve(import.meta.dirname || new URL('.', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
const INFO_DEFAULT = ['mid_right300', 'flick_right40'];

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

async function recordBoth(ctx, groupName, pose, casesFile, { terrain = false, enginePage = '01_imagery.html' } = {}) {
  const cases = loadCases(casesFile);
  const tag = `${groupName}_${pose}`;
  const cesiumUrl = `${ctx.refUrl}/cesium_input.html?terrain=${terrain ? 1 : 0}`;
  const engineUrl = `${ctx.args.engine}/examples/${enginePage}`;
  const cPath = resolve(ctx.out, `cesium_${tag}.json`);
  const ePath = resolve(ctx.out, `engine_${tag}.json`);
  if (!ctx.args.skipCesium) await record('cesium', cesiumUrl, pose, cases, cPath);
  if (!ctx.args.skipEngine) await record('engine', engineUrl, pose, cases, ePath);
  if (!existsSync(cPath) || !existsSync(ePath)) return { group: tag, verdict: 'SKIP', rows: [], note: '缺一侧录制（--skip-* 或录制失败）' };
  const cs = JSON.parse(readFileSync(cPath, 'utf8'));
  const en = JSON.parse(readFileSync(ePath, 'utf8'));
  if (cs.error || en.error) {
    return { group: tag, verdict: 'FAIL', rows: [], note: `录制出错 — Cesium: ${cs.error || '-'} | 引擎: ${en.error || '-'}（页面是否就绪？录制期间是否动过鼠标？）` };
  }
  // 甩动规则：任一侧合格甩动按住 ≥400 ms → 整组重录一次
  const flickCases = cases.filter((c) => (c.stepDelay ?? 0.06) <= 0.02);
  if (flickCases.length) {
    const slow = (rec) => rec.cases.some((rc) => flickCases.some((fc) => fc.name === rc.case) && rc.press_to_release_ms >= 400);
    if (slow(cs) || slow(en)) {
      console.log(`[${tag}] 检测到按住 ≥400 ms 的甩动样本，重录该组一次`);
      if (!ctx.args.skipCesium) await record('cesium', cesiumUrl, pose, cases, cPath);
      if (!ctx.args.skipEngine) await record('engine', engineUrl, pose, cases, ePath);
    }
  }
  const { rows, ok } = compare(JSON.parse(readFileSync(cPath, 'utf8')), JSON.parse(readFileSync(ePath, 'utf8')), { terrain, infoCases: INFO_DEFAULT });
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
      else if (g === 'terrain') for (const pose of ['P3', 'P6']) report.results.push(await recordBoth(ctx, g, pose, 'cases.json', { terrain: true, enginePage: '14_terrain.html' }));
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
