/**
 * report.mjs — result.json（schemaVersion 1）→ markdown 报告（纯函数，不碰文件系统）。
 *
 * 大白话：把体检数据排成人能读的表——环境一行、每场景一张帧时间表 + 一张预算裁决表，
 * 末尾固定附「口径注记」说明数字是怎么量的、哪些不能跨引擎比。
 *
 * 专业版：所有数字来自 Node 端 stats.mjs 的分位统计；`n/a` 表示该项无样本（如 GPU 计时
 * 回退到 rAF 时 `metrics.gpu = null`）。
 */
import { BUDGET_METRICS, resolveMetricValue } from './schema.mjs';

const fmt = (v, digits = 3) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : 'n/a');
const fmtSigned = (v, digits = 3) => (typeof v === 'number' && Number.isFinite(v) ? `${v > 0 ? '+' : ''}${v.toFixed(digits)}` : 'n/a');
const fmtPct = (v) => (typeof v === 'number' && Number.isFinite(v) ? `${v > 0 ? '+' : ''}${v.toFixed(1)}%` : 'n/a');
const esc = (s) => String(s ?? '').replace(/\|/g, '\\|').replace(/\r?\n/g, ' ');
const strOrNull = (v) => (typeof v === 'string' && v.length > 0 ? v : null);
const finiteOrNull = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** `--compare` 输出对比的关键指标（与预算判定指标 + p95 参考）。 */
export const COMPARE_METRICS = Object.freeze([
  'gpu.medianMs', 'gpu.p95Ms', 'cpu.medianMs', 'cpu.p95Ms', 'frame.medianMs', 'load.ms',
]);

/** 单项指标 delta（当前 − 上次）；任一侧缺失 / 非有限 → delta 与 deltaPct 为 null（不编造）。 */
export function metricDelta(prev, curr) {
  const p = finiteOrNull(prev);
  const c = finiteOrNull(curr);
  if (p === null || c === null) return { prev: p, current: c, delta: null, deltaPct: null };
  const delta = c - p;
  return { prev: p, current: c, delta, deltaPct: p !== 0 ? (delta / p) * 100 : null };
}

/**
 * 组装 `result.compare`（当前 run 与上次 result.json 的逐场景关键指标 delta；仅信息展示）。
 * 上次缺该场景 / 缺指标 → prev 为 null、delta 为 null；场景按当前顺序输出。
 * @param {object[]} currentScenes 本次 result.scenes
 * @param {object|null} prevResult 上次 result.json（可为空对象 / 缺 scenes）
 * @param {{ file?: string|null }} [opts]
 */
export function buildCompareSummary(currentScenes, prevResult, { file = null } = {}) {
  const prevScenes = prevResult && Array.isArray(prevResult.scenes) ? prevResult.scenes : [];
  const prevByName = new Map();
  for (const s of prevScenes) {
    if (s && typeof s.name === 'string' && !prevByName.has(s.name)) prevByName.set(s.name, s);
  }
  const rows = [];
  for (const s of Array.isArray(currentScenes) ? currentScenes : []) {
    if (!s || typeof s.name !== 'string') continue;
    const prev = prevByName.get(s.name) ?? null;
    const metrics = {};
    for (const metric of COMPARE_METRICS) {
      metrics[metric] = metricDelta(prev ? resolveMetricValue(prev, metric) : null, resolveMetricValue(s, metric));
    }
    rows.push({ scene: s.name, prevFound: prev !== null, metrics });
  }
  return {
    file: strOrNull(file),
    prevRunId: strOrNull(prevResult && prevResult.runId),
    prevStartedAt: strOrNull(prevResult && prevResult.startedAt),
    prevGitCommit: prevResult && prevResult.git ? strOrNull(prevResult.git.commit) : null,
    rows,
  };
}

function rangeText(values) {
  if (!Array.isArray(values) || values.length === 0) return '';
  if (values.length === 1) return `(${values.length} run)`;
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  return `(${values.length} runs: ${fmt(lo, 3)}–${fmt(hi, 3)})`;
}

function verdictLabel(scene) {
  if (scene.skipped) return scene.budget && scene.budget.verdict === 'fail' ? 'FAIL (skipped in --check)' : 'SKIPPED';
  if (scene.ok !== true) return 'FAIL';
  if (scene.budget && scene.budget.verdict === 'fail') return 'FAIL (budget)';
  if (scene.budget && scene.budget.verdict === 'skipped') return 'SKIPPED';
  return 'PASS';
}

function metricRow(label, obj, result, metricKey) {
  const values = result && result.repeatValues ? result.repeatValues[metricKey] : null;
  if (!obj) {
    return `| ${label} | — | 0 | n/a | n/a | n/a | n/a | n/a | ${obj === null ? 'GPU timing unavailable' : ''} |`;
  }
  return `| ${label} | ${esc(obj.source ?? '—')} | ${obj.samples ?? 0} | ${fmt(obj.meanMs)} | ${fmt(obj.medianMs)} | ${fmt(obj.p95Ms)} | ${fmt(obj.minMs)} | ${fmt(obj.maxMs)} | ${rangeText(values)} |`;
}

function renderScene(scene) {
  const m = scene.metrics || {};
  const b = scene.budget || {};
  const lines = [];
  lines.push(`### ${scene.name} — ${verdictLabel(scene)}`);
  lines.push('');
  lines.push(`- config: warmup ${scene.config?.warmupFrames} frames → sample ${scene.config?.sampleFrames} frames × repeat ${scene.config?.repeat}` +
    `；duration ${fmt(scene.durationMs, 0)} ms`);
  if (scene.skipped) {
    lines.push(`- skipReason: ${esc(scene.skipReason)}`);
  }
  if (scene.error) {
    lines.push(`- error: ${esc(String(scene.error).split('\n')[0])}`);
  }
  lines.push(`- load: ${fmt(scene.load?.ms)} ms${scene.load?.readyCriterion ? `（criterion: ${esc(scene.load.readyCriterion)}）` : ''}`);
  if (m.gpuFallbackReason) {
    lines.push(`- GPU timing: rAF fallback（${esc(m.gpuFallbackReason)}）`);
  }
  lines.push('');
  lines.push('| metric | source | samples | mean (ms) | median (ms) | p95 (ms) | min (ms) | max (ms) | repeat range (median) |');
  lines.push('|---|---|---:|---:|---:|---:|---:|---:|---|');
  lines.push(metricRow('gpu', m.gpu, scene, 'gpu.medianMs'));
  lines.push(metricRow('cpu', m.cpu, scene, 'cpu.medianMs'));
  lines.push(metricRow('frame', m.frame, scene, 'frame.medianMs'));
  lines.push('');
  // 门控下 frame.median 是去节流 rAF 节拍（0.2–0.9 ms），1000/median 会显示数千，≠ 有效渲染帧率
  const st = scene.state && typeof scene.state === 'object' ? scene.state : {};
  const gatedFrames = finiteOrNull(st.gpuGatedFrames) ?? 0;
  const sw = st.samplingWindow && typeof st.samplingWindow === 'object' ? st.samplingWindow : null;
  if (gatedFrames > 0) {
    const win = sw ? `采样窗真渲染 ${fmt(sw.renderedFrames, 0)} / ${fmt(sw.rafFrames, 0)} rAF` : 'samplingWindow 未上报';
    lines.push(`- fps（1000 / frame.median；**门控生效时为 rAF 节拍 fps**，gpuGatedFrames=${gatedFrames} 为启动以来累计值，${win}；有效渲染帧率 ≠ 此行）: ${fmt(m.fps, 1)}`);
  } else {
    lines.push(`- fps（1000 / frame.median）: ${fmt(m.fps, 1)}`);
  }
  lines.push(`- workload: \`${esc(JSON.stringify(scene.workload ?? {}))}\``);
  const p = scene.probes || {};
  lines.push(`- probes: nonBgRatio ${fmt(p.nonBgRatio)}，variance ${fmt(p.variance, 1)}，points ${Array.isArray(p.points) ? p.points.length : 0}` +
    `，pageErrors ${Array.isArray(p.pageErrors) ? p.pageErrors.length : 0}，cdpErrors ${Array.isArray(p.cdpErrors) ? p.cdpErrors.length : 0}`);
  lines.push(`- state: \`${esc(JSON.stringify(scene.state ?? {}))}\``);
  lines.push(`- memory: jsHeap ${fmt(scene.memory?.jsHeapMB, 1)} MB，vramEstimate ${fmt(scene.memory?.vramEstimateMB, 1)} MB`);
  if (scene.lod && typeof scene.lod === 'object') {
    lines.push(`- lod: supported=${scene.lod.supported === true}${scene.lod.reason ? `（${esc(scene.lod.reason)}）` : ''}` +
      (scene.lod.modes ? `；modes: \`${esc(JSON.stringify(scene.lod.modes))}\`` : ''));
  }
  if (scene.cleanup) {
    const c = scene.cleanup;
    lines.push(`- cleanup: chromeExited=${c.chromeExited}，remaining=${c.chromeProcessesRemaining ?? 'n/a'}，viteExited=${c.viteExited}` +
      `，profileRemoved=${c.profileRemoved}，killErrors=${Array.isArray(c.killErrors) ? c.killErrors.length : 0}`);
  } else {
    lines.push('- cleanup: 未上报');
  }
  if (b.checks && b.checks.length > 0) {
    lines.push('');
    lines.push(`- budget: verdict **${b.verdict}**（mode ${b.checkMode ?? 'collect'}，machineMatch ${b.machineMatch}` +
      `${b.baselineKey ? `，fingerprint \`${esc(b.baselineKey)}\`` : ''}）`);
    lines.push('');
    lines.push('| check | kind | value | baseline / threshold | verdict | reason |');
    lines.push('|---|---|---:|---|---|---|');
    for (const c of b.checks) {
      const ref = c.kind === 'regression'
        ? `baseline ${fmt(c.baseline)}（+${c.regressionPct ?? '-'}%，min Δ ${fmt(c.minAbsMs)} ms；spread ${fmt(c.baselineSpreadPct, 1)}%）`
        : c.kind === 'limit'
          ? `max ${fmt(c.limitMax)}`
          : c.limitMin !== undefined
            ? `min ${c.limitMin}`
            : c.limitMax !== undefined
              ? `max ${c.limitMax}`
              : '—';
      const value = typeof c.value === 'number' ? fmt(c.value) : String(c.value ?? '');
      lines.push(`| ${esc(c.metric)} | ${esc(c.kind ?? '')} | ${esc(value)} | ${esc(ref)} | ${esc(c.verdict)} | ${esc(c.reason ?? '')} |`);
    }
  }
  for (const w of Array.isArray(b.warnings) ? b.warnings : []) lines.push(`- warning: ${esc(w)}`);
  lines.push('');
  return lines.join('\n');
}

function renderCompare(cmp) {
  const lines = [];
  lines.push('## 与上次对比（--compare）');
  lines.push('');
  if (!cmp || typeof cmp !== 'object') return lines;
  if (cmp.error) {
    lines.push(`- 上次结果读取失败（忽略，仅信息展示）：${esc(cmp.error)}${cmp.file ? `（\`${esc(cmp.file)}\`）` : ''}`);
    lines.push('');
    return lines;
  }
  const prevBits = [];
  if (cmp.prevRunId) prevBits.push(`runId ${cmp.prevRunId}`);
  if (cmp.prevGitCommit) prevBits.push(`git ${cmp.prevGitCommit}`);
  if (cmp.prevStartedAt) prevBits.push(`startedAt ${cmp.prevStartedAt}`);
  lines.push(`- prev: \`${esc(cmp.file ?? 'n/a')}\`${prevBits.length ? `（${esc(prevBits.join('，'))}）` : ''}`);
  lines.push('- 仅信息展示，不参与预算判定与退出码；Δ = 当前 − 上次，Δ% 相对上次（上次缺失 / 为 0 → n/a）。');
  lines.push('');
  const rows = Array.isArray(cmp.rows) ? cmp.rows : [];
  if (rows.length === 0) {
    lines.push('_无可对比场景_');
    lines.push('');
    return lines;
  }
  lines.push('| scene | metric | prev | current | Δ | Δ% |');
  lines.push('|---|---|---:|---:|---:|---:|');
  for (const row of rows) {
    for (const metric of COMPARE_METRICS) {
      const m = row && row.metrics && row.metrics[metric] ? row.metrics[metric] : {};
      lines.push(`| ${esc(row.scene)} | ${metric} | ${fmt(m.prev)} | ${fmt(m.current)} | ${fmtSigned(m.delta)} | ${fmtPct(m.deltaPct)} |`);
    }
  }
  lines.push('');
  return lines;
}

/**
 * 渲染整份报告。含：元信息、环境表、汇总、逐场景表 + 预算裁决表、口径注记。
 * @param {object} result validateResult 通过的 result.json 对象
 */
export function renderReport(result) {
  const r = result || {};
  const env = r.env || {};
  const check = r.check || {};
  const scenes = Array.isArray(r.scenes) ? r.scenes : [];
  const warnings = Array.isArray(check.warnings) ? check.warnings : [];
  const lines = [];
  lines.push(`# CesiumGPU 性能基准报告 — ${r.runId ?? 'unknown'}`);
  lines.push('');
  lines.push(`- startedAt: ${r.startedAt ?? 'n/a'}；duration: ${fmt(r.durationMs, 0)} ms`);
  lines.push(`- git: ${r.git?.commit ?? 'unknown'}${r.git?.dirty ? '（dirty worktree）' : ''}`);
  lines.push('');
  lines.push('## 环境');
  lines.push('');
  lines.push('| field | value |');
  lines.push('|---|---|');
  const adapter = env.adapter;
  const adapterText = adapter
    ? `${adapter.vendor ?? '?'} / ${adapter.architecture ?? '?'} / ${adapter.device ?? '?'} — ${adapter.description ?? ''}` +
      `；timestampQuery=${adapter.timestampQuery}；maxStorageBufferBindingSize=${adapter.maxStorageBufferBindingSize ?? '?'}；maxTextureDimension2D=${adapter.maxTextureDimension2D ?? '?'}`
    : 'n/a（无 WebGPU adapter 信息）';
  lines.push(`| node | ${esc(env.node)} |`);
  lines.push(`| os | ${esc(env.os)} |`);
  lines.push(`| cpu | ${esc(env.cpu)} |`);
  lines.push(`| vite | ${esc(env.vite)} |`);
  lines.push(`| browser | ${esc(env.browser)}（${esc(env.browserPath)}） |`);
  lines.push(`| adapter | ${esc(adapterText)} |`);
  lines.push(`| viewport | ${env.viewport ? `${env.viewport.width}×${env.viewport.height} @ dpr ${env.viewport.dpr}（canvas ${env.viewport.canvasWidth}×${env.viewport.canvasHeight}）` : 'n/a'}${env.viewportOverride === false ? '；CDP override 失败，按实测' : env.viewportOverride === true ? '；CDP override 1280×720' : ''} |`);
  lines.push(`| gpuFingerprint | ${esc(env.gpuFingerprint)} |`);
  lines.push('');
  lines.push('## 汇总');
  lines.push('');
  const passed = scenes.filter((s) => !s.skipped && s.ok === true && s.budget?.verdict !== 'fail').length;
  const failed = scenes.filter((s) => !s.skipped && (s.ok !== true || s.budget?.verdict === 'fail')).length;
  const skipped = scenes.filter((s) => s.skipped).length;
  lines.push(`- check: **${check.ok ? 'PASS' : 'FAIL'}**（scenes ${scenes.length}：pass ${passed}，fail ${failed}，skipped ${skipped}；sceneFailures ${check.sceneFailures ?? 0}，budgetFailures ${check.budgetFailures ?? 0}）`);
  for (const w of warnings) lines.push(`- warning: ${esc(w)}`);
  if (warnings.length === 0) lines.push('- warnings: none');
  lines.push('');
  lines.push('## 场景');
  lines.push('');
  if (scenes.length === 0) lines.push('_无场景结果_');
  for (const s of scenes) lines.push(renderScene(s));
  if (r.compare && typeof r.compare === 'object') lines.push(...renderCompare(r.compare));
  lines.push('## 口径注记');
  lines.push('');
  lines.push('- **主指标 = `gpu.medianMs` / `cpu.medianMs`**（及各自 p95）；`frame` 只是页面 rAF 间隔参考（Chrome 已加 `--disable-frame-rate-limit --disable-gpu-vsync`，无头下仍可能被合成器节拍卡住而饱和，不作回归主指标）。');
  lines.push('- GPU 帧时间：`timestamp-query` 起止时间戳括住整帧命令（`GpuFrameTimer`，`ViewerOptions.gpuTiming`）；有效样本里 ≤0 的占比 >50%，或中位 `gpuMs > max(frame 中位 × 1.5 + 0.5 ms, 50 ms)`（绝对值下限 50 ms：去帧率限制后 GPU-bound 帧的 GPU 耗时本就可大于 rAF 间隔，不按帧时倍数误伤），判为不可信 → 整场 `timingSource = raf-fallback`、`metrics.gpu = null`、原因 `implausible-gpu-samples`（硬失败）。');
  lines.push('- CPU 帧时间：`Scene.render()` 同步耗时（含命令编码与提交，不含浏览器合成）。');
  lines.push('- 判定值：各 repeat 的中位数再取中位（`repeat range` 列给出 repeat 间的范围）；预算判定指标：' + BUDGET_METRICS.join('、') + '。');
  lines.push('- 预算：硬失败对任何机器生效（`--check` 下被 `requires()` 跳过的场景也算失败）；相对回归（delta > base × pct% 且 delta > minAbsMs）只在机器指纹匹配基线时判定，且按指标做噪声护栏——基线该指标 repeat 离散度 > 阈值时只把这个指标的回归失败降为 warning；绝对上限 `limits.max` 只对参考机（`referenceMachine` 指纹前缀 / 浏览器主版本）生效，其它机器记 `limits-skipped-nonreference` 警告。');
  lines.push('- 本报告只陈述本次实测（环境见上表）；不同机器 / 浏览器 / 视口的数字不可直接比较，跨引擎对比见 `comparisons` 段及其口径差异清单。');
  lines.push('');
  if (Array.isArray(r.comparisons) && r.comparisons.length > 0) {
    lines.push('## 对比');
    lines.push('');
    for (const c of r.comparisons) lines.push(`- ${esc(JSON.stringify(c))}`);
    lines.push('');
  }
  return lines.join('\n');
}
