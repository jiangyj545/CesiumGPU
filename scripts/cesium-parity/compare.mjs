// compare.mjs — 逐 case 对比两份 dragtest 录制（Cesium 真值 vs 引擎）。
// 语义移植自 .omc/tmp/midtilt/compare.py。
//
// 用法：node scripts/cesium-parity/compare.mjs <cesium.json> <engine.json> [--terrain] [--info a,b] [--left a,b] [--json out.json]
// 口径（椭球面，同机位同事件）：
//   before 位姿一致（|Δlon|,|Δlat| ≤ 0.002°、pitch/heading ≤ 0.3°）
//   每步 Δpitch / Δheading 与 Cesium 之差 ≤ 0.05°（--terrain 放宽到 0.3°：两边地形网格 / 拾取高度有米级差）
//   终态（松手 +2.5 s）pitch/heading ≤ 0.3°；高度 ≤ max(50 m, 3%)（terrain：中键只看贴地语义）
//   钳制语义：Cesium 终态 pitch < −89.5 → 引擎 −90±0.1；Cesium 终态高度 ≤ 3 m（贴地）→ 引擎 ≤ 10 m
//   惯性：Cesium 松手后变化 > 1° 则引擎须 > 0.5°；Cesium < 0.2° 则引擎 ≤ 1°
//   --info 列出的 case 只报告不判红（Cesium 自身在合成事件下不稳定/有粘性状态跳变的 case）
// 左键 case（--left 列出，缺省按名前缀 left_；spin3D→pan3D 不改 pitch/heading，改看星下点）：
//   每步 |Δlat_E/Δlat_C − 1| ≤ 3%、|Δlon| 同（Cesium 该步位移 < 2e-6° 时跳过）；地形组同样判终态高度 ≤ 3%
//   松手后：慢拖（按住 ≥400 ms，无惯性）两边星下点位移 ≤ 25% 单步；甩动两边都有惯性且方向一致
// 地下组（--underground，Cesium scene.cameraUnderground：左键 = strafe 纯平移、中键 = 地下 pivot）：
//   每步 Δpitch / Δheading ≤ 0.05°（角度与地形无关）；终态高度 ≤ max(3%, 2 m)（strafe 量级只有米级，用绝对 m）；
//   左键每步按位移矢量比较：Cesium 该步 < 1e-6° → |ΔE − ΔC| ≤ 2e-6°，否则 |ΔE − ΔC| ≤ max(3 m, 3%)。
// 退出码：全 PASS → 0，否则 1。

import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { dirname } from 'node:path';

export function headingDelta(a, b) {
  return ((b - a + 540.0) % 360.0) - 180.0;
}

const lonDelta = (a, b) => ((b - a + 540.0) % 360.0) - 180.0;
/** 左键每步位移比值判据：Cesium 该步位移（度）小于此值视为 0，跳过。 */
const SUBPOINT_MIN_STEP_DEG = 2e-6;
const SUBPOINT_RATIO_TOL = 0.03;
/** 慢拖松手后星下点位移上限（相对 Cesium 单步位移）。 */
const SUBPOINT_AFTER_MAX_RATIO = 0.25;
/** 地下组：Cesium 该步位移小于此值（度）只比绝对差（≤ 2e-6°）；否则 |ΔE − ΔC| ≤ max(3 m, 3%)。 */
const UNDERGROUND_TINY_STEP_DEG = 1e-6;
const UNDERGROUND_TINY_ABS_TOL_DEG = 2e-6;
const UNDERGROUND_ABS_TOL_M = 3.0;
const DEG_TO_M = 111320.0;

function load(p) {
  return JSON.parse(readFileSync(p, 'utf8'));
}

/** 星下点位移矢量（度，经度分量乘 cos lat 压成等距）。 */
function subpointStepDeg(prev, cur) {
  return [cur.lat - prev.lat, lonDelta(prev.lon, cur.lon) * Math.cos((cur.lat * Math.PI) / 180.0)];
}

export function compare(cs, en, { terrain = false, infoCases = [], leftCases = null, underground = false } = {}) {
  const tolStep = terrain && !underground ? 0.3 : 0.05;
  const tolFinal = 0.3;
  // 高度容差 3%：Cesium 深度拾取（粗网格 globe）与引擎解析拾取的 pivot 高度差带来 1–2% 半径差；地下 strafe 量级小，用绝对 2 m
  const tolHeight = (h) => Math.max(underground ? 2.0 : 50.0, 0.03 * Math.abs(h));
  const isLeft = (name) => (leftCases ? leftCases.includes(name) : name.startsWith('left_'));
  const em = new Map(en.cases.map((c) => [c.case, c]));
  const rows = [];
  let okAll = true;
  for (const c of cs.cases) {
    const name = c.case;
    const e = em.get(name);
    const left = isLeft(name);
    if (infoCases.includes(name)) {
      if (e) {
        const fc = c.after_mouseup[c.after_mouseup.length - 1].pose;
        const fe = e.after_mouseup[e.after_mouseup.length - 1].pose;
        rows.push({ case: name, verdict: 'INFO', note: `终态 C(p=${fc.pitch.toFixed(2)},h=${fc.heading.toFixed(2)},H=${fc.height.toFixed(0)}) E(p=${fe.pitch.toFixed(2)},h=${fe.heading.toFixed(2)},H=${fe.height.toFixed(0)})` });
      }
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
    // 左键：每步星下点（lat/lon）位移比值 E/C；ratios 收集样本供报告，subStep 记 Cesium 单步位移均值
    let worstRatio = 0, minRatio = Infinity, maxRatio = -Infinity, ratioN = 0, subStepC = 0, subN = 0;
    // 地下左键（strafe）：每步位移矢量的绝对差（m）与 Cesium 单步位移（m）的最大值
    let worstAbsM = 0, worstAbsOfM = 0;
    let prevC = b1, prevE = b2;
    for (let i = 0; i < n; i++) {
      const pc = c.steps[i].pose, pe = e.steps[i].pose;
      if (!pc || !pe) continue; // 快速甩动用例只在最后一步记位姿
      maxdp = Math.max(maxdp, Math.abs((pc.pitch - prevC.pitch) - (pe.pitch - prevE.pitch)));
      maxdh = Math.max(maxdh, Math.abs(headingDelta(prevC.heading, pc.heading) - headingDelta(prevE.heading, pe.heading)));
      if (left) {
        const sC = subpointStepDeg(prevC, pc), sE = subpointStepDeg(prevE, pe);
        const stepC = Math.hypot(sC[0], sC[1]), stepE = Math.hypot(sE[0], sE[1]);
        if (underground) {
          const diffDeg = Math.hypot(sE[0] - sC[0], sE[1] - sC[1]);
          if (stepC < UNDERGROUND_TINY_STEP_DEG) {
            if (diffDeg > UNDERGROUND_TINY_ABS_TOL_DEG) { ok = false; notes.push(`第 ${i + 1} 步位移绝对差 ${diffDeg.toExponential(2)}° > ${UNDERGROUND_TINY_ABS_TOL_DEG}（Cesium ${stepC.toExponential(2)}°）`); }
          } else {
            const diffM = diffDeg * DEG_TO_M, ofM = stepC * DEG_TO_M;
            worstAbsM = Math.max(worstAbsM, diffM); worstAbsOfM = Math.max(worstAbsOfM, ofM);
            if (!(diffM <= Math.max(UNDERGROUND_ABS_TOL_M, SUBPOINT_RATIO_TOL * ofM))) { ok = false; notes.push(`第 ${i + 1} 步位移差 ${(diffM).toFixed(2)} m > max(${UNDERGROUND_ABS_TOL_M} m, 3%·${ofM.toFixed(2)} m)（Cesium 单步 ${ofM.toFixed(2)} m / 引擎 ${(stepE * DEG_TO_M).toFixed(2)} m）`); }
            subStepC += stepC; subN++;
          }
        } else {
          subStepC += Math.hypot(pc.lat - prevC.lat, lonDelta(prevC.lon, pc.lon)); subN++;
          for (const [dC, dE] of [[pc.lat - prevC.lat, pe.lat - prevE.lat], [lonDelta(prevC.lon, pc.lon), lonDelta(prevE.lon, pe.lon)]]) {
            if (Math.abs(dC) < SUBPOINT_MIN_STEP_DEG) continue; // Cesium 该步位移 ≈ 0：比值无意义
            const ratio = dE / dC;
            ratioN++;
            minRatio = Math.min(minRatio, ratio); maxRatio = Math.max(maxRatio, ratio);
            worstRatio = Math.max(worstRatio, Math.abs(ratio - 1));
          }
        }
      }
      prevC = pc; prevE = pe;
    }
    if (maxdp > tolStep) { ok = false; notes.push(`每步 Δpitch 最大偏差 ${maxdp.toFixed(3)}° > ${tolStep}`); }
    if (maxdh > tolStep) { ok = false; notes.push(`每步 Δheading 最大偏差 ${maxdh.toFixed(3)}° > ${tolStep}`); }
    if (c.steps.length !== e.steps.length) { ok = false; notes.push(`步数不同 C=${c.steps.length} E=${e.steps.length}`); }
    if (left && !underground && worstRatio > SUBPOINT_RATIO_TOL) { ok = false; notes.push(`每步星下点位移比值偏差 max ${worstRatio.toFixed(3)} > ${SUBPOINT_RATIO_TOL}（E/C ∈ [${minRatio.toFixed(3)}, ${maxRatio.toFixed(3)}]）`); }
    const ratioNote = left && underground
      ? (subN ? ` | 每步位移 Cesium 均 ${(subStepC / subN * DEG_TO_M).toFixed(2)} m，E−C 最大 ${worstAbsM.toFixed(2)} m（${subN} 样本）` : ' | 每步位移 Cesium < 1e-6°（只判绝对差）')
      : left && ratioN ? ` | 每步星下点比值 E/C ${minRatio.toFixed(3)}–${maxRatio.toFixed(3)}（${ratioN} 样本）` : '';
    const fc = c.after_mouseup[c.after_mouseup.length - 1].pose;
    const fe = e.after_mouseup[e.after_mouseup.length - 1].pose;
    if (Math.abs(fc.pitch - fe.pitch) > tolFinalCase) { ok = false; notes.push(`终态 pitch C=${fc.pitch.toFixed(2)} E=${fe.pitch.toFixed(2)}`); }
    if (Math.abs(headingDelta(fc.heading, fe.heading)) > tolFinalCase) { ok = false; notes.push(`终态 heading C=${fc.heading.toFixed(2)} E=${fe.heading.toFixed(2)}`); }
    if (underground || !terrain || left) {
      if (Math.abs(fc.height - fe.height) > tolHeight(fc.height)) { ok = false; notes.push(`终态高度 C=${fc.height.toFixed(1)} E=${fe.height.toFixed(1)}（限 ${tolHeight(fc.height).toFixed(1)}）`); }
    } else if (fc.height <= 3.0 && fe.height > 10.0) {
      ok = false; notes.push(`贴地钳制未复现 C=${fc.height.toFixed(1)} E=${fe.height.toFixed(1)}`);
    }
    if (fc.pitch < -89.5 && Math.abs(fe.pitch + 90.0) > (isFlick ? 0.6 : 0.1)) { ok = false; notes.push(`正俯视钳制未复现 C=${fc.pitch.toFixed(2)} E=${fe.pitch.toFixed(2)}`); }
    const endC = c.steps[c.steps.length - 1].pose || fc;
    const endE = e.steps[e.steps.length - 1].pose || fe;
    let movedC, movedE;
    if (left) {
      // 松手后按星下点位移（度）判惯性：pan 不改 pitch/heading
      const dLatC = fc.lat - endC.lat, dLonC = lonDelta(endC.lon, fc.lon), dLatE = fe.lat - endE.lat, dLonE = lonDelta(endE.lon, fe.lon);
      movedC = Math.hypot(dLatC, dLonC); movedE = Math.hypot(dLatE, dLonE);
      const stepC = subN ? subStepC / subN : 0;
      if (isFlick) {
        // 甩动（按住 <400 ms）：两边都应有惯性且方向一致（总量按渲染帧离散求和、帧率相关，不判）
        if (!(movedC > 0 && movedE > 0)) { ok = false; notes.push(`惯性未复现：松手后星下点位移 C=${movedC.toExponential(2)}° E=${movedE.toExponential(2)}°`); }
        else if (dLatC * dLatE + dLonC * dLonE <= 0) { ok = false; notes.push('惯性方向不一致'); }
      } else {
        const limit = Math.max(1e-7, SUBPOINT_AFTER_MAX_RATIO * stepC);
        if (movedC > limit || movedE > limit) { ok = false; notes.push(`慢拖多出惯性：松手后星下点位移 C=${movedC.toExponential(2)}° E=${movedE.toExponential(2)}° > ${limit.toExponential(2)}°（25% 单步）`); }
      }
    } else {
      movedC = Math.abs(fc.pitch - endC.pitch) + Math.abs(headingDelta(endC.heading, fc.heading));
      movedE = Math.abs(fe.pitch - endE.pitch) + Math.abs(headingDelta(endE.heading, fe.heading));
      if (movedC > 1.0 && movedE < 0.5) { ok = false; notes.push(`惯性未复现：Cesium 松手后变化 ${movedC.toFixed(1)}°，引擎 ${movedE.toFixed(1)}°`); }
      if (movedC < 0.2 && movedE > 1.0) { ok = false; notes.push(`引擎多出惯性：Cesium 松手后 ${movedC.toFixed(1)}°，引擎 ${movedE.toFixed(1)}°`); }
    }
    rows.push({
      case: name, verdict: ok ? 'PASS' : 'FAIL',
      note: `每步Δpitch偏差max ${maxdp.toFixed(3)}° / Δheading ${maxdh.toFixed(3)}°${ratioNote} | 终态 C(p=${fc.pitch.toFixed(2)},h=${fc.heading.toFixed(2)},H=${fc.height.toFixed(0)}) E(p=${fe.pitch.toFixed(2)},h=${fe.heading.toFixed(2)},H=${fe.height.toFixed(0)}) | 松手后变化 C ${left ? movedC.toExponential(2) + '°' : movedC.toFixed(1) + '°'} E ${left ? movedE.toExponential(2) + '°' : movedE.toFixed(1) + '°'}` + (notes.length ? ' || ' + notes.join('; ') : ''),
    });
    okAll = okAll && ok;
  }
  return { rows, ok: okAll };
}

function parseArgs(argv) {
  const args = { positional: [], terrain: false, underground: false, info: [], left: null, json: null };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--terrain') args.terrain = true;
    else if (a === '--underground') args.underground = true;
    else if (a === '--info') args.info = (argv[++i] || '').split(',').filter(Boolean);
    else if (a === '--left') args.left = (argv[++i] || '').split(',').filter(Boolean);
    else if (a === '--json') args.json = argv[++i];
    else if (!a.startsWith('--')) args.positional.push(a);
  }
  return args;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = parseArgs(process.argv.slice(2));
  if (args.positional.length < 2) {
    console.error('用法: node compare.mjs <cesium.json> <engine.json> [--terrain] [--underground] [--info a,b] [--left a,b] [--json out.json]');
    process.exit(2);
  }
  const { rows, ok } = compare(load(args.positional[0]), load(args.positional[1]), { terrain: args.terrain, underground: args.underground, infoCases: args.info, leftCases: args.left });
  for (const r of rows) console.log(`[${r.verdict}] ${r.case}: ${r.note}`);
  const pass = rows.filter((r) => r.verdict === 'PASS').length;
  const strict = rows.filter((r) => r.verdict !== 'INFO').length;
  console.log(`\n== ${ok ? 'ALL PASS' : 'FAIL'} (${pass}/${strict}) ==`);
  if (args.json) writeFileSync(args.json, JSON.stringify({ ok, rows }, null, 1), { flag: 'w' });
  process.exit(ok ? 0 : 1);
}
