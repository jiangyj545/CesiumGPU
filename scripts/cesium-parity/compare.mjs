// compare.mjs — 逐 case 对比两份 dragtest 录制（Cesium 真值 vs 引擎）。
// 语义移植自 .omc/tmp/midtilt/compare.py。
//
// 用法：node scripts/cesium-parity/compare.mjs <cesium.json> <engine.json> [--terrain] [--info a,b] [--json out.json]
// 口径（椭球面，同机位同事件）：
//   before 位姿一致（|Δlon|,|Δlat| ≤ 0.002°、pitch/heading ≤ 0.3°）
//   每步 Δpitch / Δheading 与 Cesium 之差 ≤ 0.05°（--terrain 放宽到 0.3°：两边 DEM 不同）
//   终态（松手 +2.5 s）pitch/heading ≤ 0.3°；高度 ≤ max(50 m, 3%)（terrain：只看贴地语义）
//   钳制语义：Cesium 终态 pitch < −89.5 → 引擎 −90±0.1；Cesium 终态高度 ≤ 3 m（贴地）→ 引擎 ≤ 10 m
//   惯性：Cesium 松手后变化 > 1° 则引擎须 > 0.5°；Cesium < 0.2° 则引擎 ≤ 1°
//   --info 列出的 case 只报告不判红（Cesium 自身在合成事件下不稳定/有粘性状态跳变的 case）
// 退出码：全 PASS → 0，否则 1。

import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { dirname } from 'node:path';

export function headingDelta(a, b) {
  return ((b - a + 540.0) % 360.0) - 180.0;
}

function load(p) {
  return JSON.parse(readFileSync(p, 'utf8'));
}

export function compare(cs, en, { terrain = false, infoCases = [] } = {}) {
  const tolStep = terrain ? 0.3 : 0.05;
  const tolFinal = 0.3;
  const em = new Map(en.cases.map((c) => [c.case, c]));
  const rows = [];
  let okAll = true;
  for (const c of cs.cases) {
    const name = c.case;
    const e = em.get(name);
    if (infoCases.includes(name)) {
      if (e) {
        const fc = c.after_mouseup[c.after_mouseup.length - 1].pose;
        const fe = e.after_mouseup[e.after_mouseup.length - 1].pose;
        rows.push({ case: name, verdict: 'INFO', note: `终态 C(p=${fc.pitch.toFixed(2)},h=${fc.heading.toFixed(2)},H=${fc.height.toFixed(0)}) E(p=${fe.pitch.toFixed(2)},h=${fe.heading.toFixed(2)},H=${fe.height.toFixed(0)})` });
      }
      continue;
    }
    // 已知差异（地形组）：低空有地形时 Cesium 左键 pan3D 会随地形抬高并重新瞄准（锚点留在光标下），
    // pitch/高度随之变化；引擎左键为「拾取式手指跟地」刚体绕地心旋转（pitch/heading 不变）。椭球面两边一致。
    if (terrain && name === 'left_down80' && e) {
      const fc = c.after_mouseup[c.after_mouseup.length - 1].pose;
      const fe = e.after_mouseup[e.after_mouseup.length - 1].pose;
      rows.push({ case: name, verdict: 'INFO', note: `已知差异（Cesium pan 随地形抬高+重瞄准 vs 引擎刚体跟地）终态 C(p=${fc.pitch.toFixed(2)},H=${fc.height.toFixed(0)}) E(p=${fe.pitch.toFixed(2)},H=${fe.height.toFixed(0)})` });
      continue;
    }
    if (!e) { rows.push({ case: name, verdict: 'FAIL', note: '引擎录制缺该 case' }); okAll = false; continue; }
    const whole = (rec, tag) => (rec.before && typeof rec.before.pitch === 'number' && Array.isArray(rec.steps) && rec.steps.length
      && Array.isArray(rec.after_mouseup) && rec.after_mouseup.length && rec.after_mouseup[rec.after_mouseup.length - 1].pose
      && typeof rec.after_mouseup[rec.after_mouseup.length - 1].pose.pitch === 'number') ? '' : `${tag}录制不完整/位姿异常 ${JSON.stringify(rec.before).slice(0, 120)}`;
    const broken = whole(c, 'Cesium') || whole(e, '引擎');
    if (broken) { rows.push({ case: name, verdict: 'FAIL', note: broken }); okAll = false; continue; }
    // 甩动用例（快速模式：中间步不记位姿）：终态落在 Cesium 自身的 EPSILON2（0.01 rad ≈ 0.57°）平行带内即算一致
    //（2026-12-02 独立检查裁定 ±0.6°）；惯性总量按渲染帧离散求和、帧率相关，不判总量。
    const isFlick = c.steps.some((s) => !s.pose);
    const tolFinalCase = isFlick ? 0.6 : tolFinal;
    const notes = [];
    let ok = true;
    const b1 = c.before, b2 = e.before;
    if (Math.abs(b1.lon - b2.lon) > 0.002 || Math.abs(b1.lat - b2.lat) > 0.002 || Math.abs(b1.pitch - b2.pitch) > 0.3 || Math.abs(headingDelta(b1.heading, b2.heading)) > 0.3) {
      ok = false; notes.push(`before 不一致 C=${JSON.stringify(b1)} E=${JSON.stringify(b2)}`);
    }
    const n = Math.min(c.steps.length, e.steps.length);
    let maxdp = 0, maxdh = 0;
    let prevC = b1, prevE = b2;
    for (let i = 0; i < n; i++) {
      const pc = c.steps[i].pose, pe = e.steps[i].pose;
      if (!pc || !pe) continue; // 快速甩动用例只在最后一步记位姿
      maxdp = Math.max(maxdp, Math.abs((pc.pitch - prevC.pitch) - (pe.pitch - prevE.pitch)));
      maxdh = Math.max(maxdh, Math.abs(headingDelta(prevC.heading, pc.heading) - headingDelta(prevE.heading, pe.heading)));
      prevC = pc; prevE = pe;
    }
    if (maxdp > tolStep) { ok = false; notes.push(`每步 Δpitch 最大偏差 ${maxdp.toFixed(3)}° > ${tolStep}`); }
    if (maxdh > tolStep) { ok = false; notes.push(`每步 Δheading 最大偏差 ${maxdh.toFixed(3)}° > ${tolStep}`); }
    if (c.steps.length !== e.steps.length) { ok = false; notes.push(`步数不同 C=${c.steps.length} E=${e.steps.length}`); }
    const fc = c.after_mouseup[c.after_mouseup.length - 1].pose;
    const fe = e.after_mouseup[e.after_mouseup.length - 1].pose;
    if (Math.abs(fc.pitch - fe.pitch) > tolFinalCase) { ok = false; notes.push(`终态 pitch C=${fc.pitch.toFixed(2)} E=${fe.pitch.toFixed(2)}`); }
    if (Math.abs(headingDelta(fc.heading, fe.heading)) > tolFinalCase) { ok = false; notes.push(`终态 heading C=${fc.heading.toFixed(2)} E=${fe.heading.toFixed(2)}`); }
    if (!terrain) {
      // 高度容差 3%：Cesium 深度拾取（粗网格 globe）与引擎解析拾取的 pivot 高度差带来 1–2% 半径差
      if (Math.abs(fc.height - fe.height) > Math.max(50.0, 0.03 * Math.abs(fc.height))) { ok = false; notes.push(`终态高度 C=${fc.height.toFixed(0)} E=${fe.height.toFixed(0)}`); }
    } else if (fc.height <= 3.0 && fe.height > 10.0) {
      ok = false; notes.push(`贴地钳制未复现 C=${fc.height.toFixed(1)} E=${fe.height.toFixed(1)}`);
    }
    if (fc.pitch < -89.5 && Math.abs(fe.pitch + 90.0) > (isFlick ? 0.6 : 0.1)) { ok = false; notes.push(`正俯视钳制未复现 C=${fc.pitch.toFixed(2)} E=${fe.pitch.toFixed(2)}`); }
    const endC = c.steps[c.steps.length - 1].pose || fc;
    const endE = e.steps[e.steps.length - 1].pose || fe;
    const movedC = Math.abs(fc.pitch - endC.pitch) + Math.abs(headingDelta(endC.heading, fc.heading));
    const movedE = Math.abs(fe.pitch - endE.pitch) + Math.abs(headingDelta(endE.heading, fe.heading));
    if (movedC > 1.0 && movedE < 0.5) { ok = false; notes.push(`惯性未复现：Cesium 松手后变化 ${movedC.toFixed(1)}°，引擎 ${movedE.toFixed(1)}°`); }
    if (movedC < 0.2 && movedE > 1.0) { ok = false; notes.push(`引擎多出惯性：Cesium 松手后 ${movedC.toFixed(1)}°，引擎 ${movedE.toFixed(1)}°`); }
    rows.push({
      case: name, verdict: ok ? 'PASS' : 'FAIL',
      note: `每步Δpitch偏差max ${maxdp.toFixed(3)}° / Δheading ${maxdh.toFixed(3)}° | 终态 C(p=${fc.pitch.toFixed(2)},h=${fc.heading.toFixed(2)},H=${fc.height.toFixed(0)}) E(p=${fe.pitch.toFixed(2)},h=${fe.heading.toFixed(2)},H=${fe.height.toFixed(0)}) | 松手后变化 C ${movedC.toFixed(1)}° E ${movedE.toFixed(1)}°` + (notes.length ? ' || ' + notes.join('; ') : ''),
    });
    okAll = okAll && ok;
  }
  return { rows, ok: okAll };
}

function parseArgs(argv) {
  const args = { positional: [], terrain: false, info: [], json: null };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--terrain') args.terrain = true;
    else if (a === '--info') args.info = (argv[++i] || '').split(',').filter(Boolean);
    else if (a === '--json') args.json = argv[++i];
    else if (!a.startsWith('--')) args.positional.push(a);
  }
  return args;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = parseArgs(process.argv.slice(2));
  if (args.positional.length < 2) {
    console.error('用法: node compare.mjs <cesium.json> <engine.json> [--terrain] [--info a,b] [--json out.json]');
    process.exit(2);
  }
  const { rows, ok } = compare(load(args.positional[0]), load(args.positional[1]), { terrain: args.terrain, infoCases: args.info });
  for (const r of rows) console.log(`[${r.verdict}] ${r.case}: ${r.note}`);
  const pass = rows.filter((r) => r.verdict === 'PASS').length;
  const strict = rows.filter((r) => r.verdict !== 'INFO').length;
  console.log(`\n== ${ok ? 'ALL PASS' : 'FAIL'} (${pass}/${strict}) ==`);
  if (args.json) writeFileSync(args.json, JSON.stringify({ ok, rows }, null, 1), { flag: 'w' });
  process.exit(ok ? 0 : 1);
}
