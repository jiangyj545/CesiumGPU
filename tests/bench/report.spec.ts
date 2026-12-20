import { describe, expect, it } from 'vitest';
import { aggregateRepeats, buildEnv, evaluateSceneBudget, summarizeCheck } from '../../scripts/bench/lib/schema.mjs';
import { COMPARE_METRICS, buildCompareSummary, metricDelta, renderReport } from '../../scripts/bench/lib/report.mjs';

const CLEAN = { chromeExited: true, chromeProcessesRemaining: 0, processScanSkipped: false, killErrors: [], viteExited: true, profileRemoved: true };
const FP = 'nvidia-blackwell-chrome158-1280x720';

function makeResult({ detailsOver = {}, check = true, baselines = {} } = {}) {
  const details = {
    gpuMs: [4, 5, 6, 5, 5], cpuMs: [1, 1.1, 1.2], frameMs: [16, 16.5, 16.2],
    load: { ms: 1234, readyCriterion: 'drawn>0 && whenReady' },
    workload: { tiles: 160, drawnTiles: 42 },
    probes: { nonBgRatio: 0.42, variance: 321.5, points: [], pageErrors: [], cdpErrors: [] },
    state: { width: 1280, height: 720, taa: false },
    cleanup: { ...CLEAN },
    ...detailsOver,
  };
  const entries = aggregateRepeats('city-tiles', [details], { budgetKey: 'city-tiles', config: { warmupFrames: 240, sampleFrames: 300, repeat: 1 }, durationMs: 2000 });
  const budgets = { defaults: { minValidSamples: 1, maxBaselineSpreadPct: 25, probes: { nonBgRatioMin: 0.05, varianceMin: 100 } }, scenes: {} };
  for (const e of entries) {
    e.budget = evaluateSceneBudget(e, { budgets, baselines, gpuFingerprint: FP, check, requireBaseline: false }).budget;
  }
  return {
    schemaVersion: 1,
    runId: '20261218-153000',
    startedAt: '2026-12-18T07:30:00.000Z',
    durationMs: 4321,
    git: { commit: '136ca3a', dirty: true },
    env: buildEnv({
      browser: 'Chrome/158.0.0.0', browserMajor: 158, browserPath: 'C:/chrome.exe',
      adapter: { vendor: 'nvidia', architecture: 'blackwell', device: 'rtx', description: 'NVIDIA GeForce RTX 5090', timestampQuery: true, maxStorageBufferBindingSize: 134217728, maxTextureDimension2D: 32768 },
      viewport: { width: 1280, height: 720, dpr: 1 },
    }, { repoRoot: process.cwd(), viteVersion: '5.4.21' }),
    scenes: entries,
    comparisons: [],
    check: summarizeCheck(entries, []),
  };
}

describe('bench/lib/report', () => {
  it('渲染头部 / 环境表 / 场景表 / 预算表 / 口径注记', () => {
    const md = renderReport(makeResult());
    expect(md).toContain('# CesiumGPU 性能基准报告 — 20261218-153000');
    expect(md).toContain('## 环境');
    expect(md).toContain('| gpuFingerprint | nvidia-blackwell-chrome158-1280x720 |');
    expect(md).toContain('NVIDIA GeForce RTX 5090');
    expect(md).toContain('dirty worktree');
    expect(md).toContain('## 场景');
    expect(md).toContain('### city-tiles — PASS');
    expect(md).toContain('| metric | source | samples | mean (ms) | median (ms) | p95 (ms) | min (ms) | max (ms) | repeat range (median) |');
    expect(md).toContain('| gpu | timestamp-query | 5 | 5.000 | 5.000 | 6.000 | 4.000 | 6.000 |');
    expect(md).toContain('| cpu | — | 3 |');
    expect(md).toContain('| frame | rAF | 3 |');
    expect(md).toContain('load: 1234.000 ms（criterion: drawn>0 && whenReady）');
    expect(md).toContain('"tiles":160');
    expect(md).toContain('nonBgRatio 0.420');
    expect(md).toContain('cleanup: chromeExited=true');
    expect(md).toContain('- budget: verdict **pass**');
    expect(md).toContain('| scene.ok | hard |');
    expect(md).toContain('## 口径注记');
    expect(md).toContain('timestamp-query');
    expect(md).toContain('不可直接比较');
    expect(md).toContain('主指标 = `gpu.medianMs` / `cpu.medianMs`');
    expect(md).toContain('implausible-gpu-samples');
    expect(md).toContain('limits-skipped-nonreference');
  });

  it('失败场景与警告可见；GPU 回退时标注 raf fallback 且 gpu 行标 n/a', () => {
    const r = makeResult({ detailsOver: { timingSource: 'raf-fallback', gpuFallbackReason: 'gpu>frame*1.5+0.5' }, check: false, baselines: {} });
    const md = renderReport(r);
    expect(md).toContain('### city-tiles — FAIL');
    expect(md).toContain('GPU timing: rAF fallback（gpu>frame*1.5+0.5）');
    expect(md).toContain('| gpu | — | 0 | n/a | n/a | n/a | n/a | n/a |');
    expect(md).toContain('| gpu.timing | hard |');
    expect(md).toContain('check: **FAIL**');
  });

  it('门控生效（state.gpuGatedFrames>0）时 fps 行改标 rAF 节拍并给出采样窗真渲染帧数（防误读为有效渲染帧率）；未门控保持旧文案', () => {
    // 红-proof 变异点：report.mjs 无条件走旧 fps 文案 → 本断言 red。
    const md = renderReport(makeResult({
      detailsOver: {
        state: {
          width: 1280, height: 720, gpuBackpressureGating: true, gpuGatedFrames: 900, gpuHeldFrames: 880,
          samplingWindow: { targetRenderedFrames: 300, renderedFrames: 300, rafFrames: 1200, capped: false, warmupCapped: false },
        },
      },
      check: false,
    }));
    expect(md).toContain('门控生效时为 rAF 节拍 fps');
    expect(md).toContain('gpuGatedFrames=900');
    expect(md).toContain('采样窗真渲染 300 / 1200 rAF');
    const plain = renderReport(makeResult({ check: false }));
    expect(plain).toContain('- fps（1000 / frame.median）:');
    expect(plain).not.toContain('门控生效时为 rAF 节拍 fps');
  });

  it('空场景列表也能渲染（环境不可用时的失败结果）', () => {
    const md = renderReport({
      schemaVersion: 1, runId: 'x', startedAt: '2026-12-18T00:00:00.000Z', durationMs: 0,
      git: { commit: 'unknown', dirty: null },
      env: buildEnv({}, { repoRoot: process.cwd(), viteVersion: null }),
      scenes: [], comparisons: [], check: { ok: false, sceneFailures: 0, budgetFailures: 0, warnings: ['environment-unavailable:找不到 Chrome'] },
    });
    expect(md).toContain('_无场景结果_');
    expect(md).toContain('environment-unavailable:找不到 Chrome');
    expect(md).toContain('| adapter | n/a（无 WebGPU adapter 信息） |');
  });
});

describe('bench/lib/report：--compare 趋势表（仅信息展示）', () => {
  it('metricDelta：Δ = 当前 − 上次，Δ% 相对上次；缺值 / 上次为 0 → null', () => {
    expect(metricDelta(1, 1.25)).toEqual({ prev: 1, current: 1.25, delta: 0.25, deltaPct: 25 });
    expect(metricDelta(2, 1.5)).toEqual({ prev: 2, current: 1.5, delta: -0.5, deltaPct: -25 });
    expect(metricDelta(null, 1)).toEqual({ prev: null, current: 1, delta: null, deltaPct: null });
    expect(metricDelta(1, undefined)).toEqual({ prev: 1, current: null, delta: null, deltaPct: null });
    expect(metricDelta(Number.NaN, 1)).toEqual({ prev: null, current: 1, delta: null, deltaPct: null });
    expect(metricDelta(0, 5)).toEqual({ prev: 0, current: 5, delta: 5, deltaPct: null });
  });

  it('buildCompareSummary：逐场景关键指标 delta；上次缺场景 / 缺指标容错为 null', () => {
    const cur = makeResult({ detailsOver: { gpuMs: [5, 5, 6, 5, 5], load: { ms: 1250, readyCriterion: 'drawn>0 && whenReady' } } });
    const prev = makeResult({ detailsOver: { gpuMs: [4, 4, 4, 4, 4], load: { ms: 1000, readyCriterion: 'drawn>0 && whenReady' } } });
    prev.runId = '20261217-120000';
    prev.scenes.push({ ...prev.scenes[0], name: 'extra-scene' });
    const cmp = buildCompareSummary(cur.scenes, prev, { file: 'prev/result.json' });
    expect(cmp.file).toBe('prev/result.json');
    expect(cmp.prevRunId).toBe('20261217-120000');
    expect(cmp.prevGitCommit).toBe('136ca3a');
    expect(cmp.rows.map((r) => r.scene)).toEqual(['city-tiles']);
    const row = cmp.rows[0];
    expect(row.prevFound).toBe(true);
    expect(row.metrics['gpu.medianMs']).toEqual({ prev: 4, current: 5, delta: 1, deltaPct: 25 });
    expect(row.metrics['gpu.p95Ms']).toEqual({ prev: 4, current: 6, delta: 2, deltaPct: 50 });
    expect(row.metrics['load.ms'].prev).toBe(1000);
    expect(row.metrics['load.ms'].current).toBe(1250);
    expect(row.metrics['load.ms'].delta).toBe(250);
    expect(row.metrics['load.ms'].deltaPct).toBeCloseTo(25, 6);
    // 当前场景不在上次结果 → prev / delta 全 null（不编造）
    const missing = buildCompareSummary(cur.scenes, { runId: 'old', scenes: [] }, { file: 'x.json' });
    expect(missing.rows[0].prevFound).toBe(false);
    expect(missing.rows[0].metrics['gpu.medianMs']).toEqual({ prev: null, current: 5, delta: null, deltaPct: null });
    // prevResult 缺 scenes / 为 null 不抛
    expect(buildCompareSummary(cur.scenes, null).rows).toHaveLength(1);
    expect(buildCompareSummary(cur.scenes, {}).rows[0].prevFound).toBe(false);
    expect(COMPARE_METRICS).toEqual(expect.arrayContaining(['gpu.medianMs', 'gpu.p95Ms', 'cpu.medianMs', 'cpu.p95Ms', 'frame.medianMs', 'load.ms']));
  });

  it('renderReport：带 compare 时输出 delta 表（不参与退出码/预算）；无 compare 不输出；读失败只留说明', () => {
    expect(renderReport(makeResult())).not.toContain('## 与上次对比（--compare）');
    const cur = makeResult();
    const prev = makeResult();
    prev.scenes[0].metrics.gpu.medianMs = 4;
    cur.compare = buildCompareSummary(cur.scenes, prev, { file: 'prev/result.json' });
    const md = renderReport(cur);
    expect(md).toContain('## 与上次对比（--compare）');
    expect(md).toContain('prev: `prev/result.json`（runId 20261218-153000，git 136ca3a');
    expect(md).toContain('| scene | metric | prev | current | Δ | Δ% |');
    expect(md).toContain('| city-tiles | gpu.medianMs | 4.000 | 5.000 | +1.000 | +25.0% |');
    expect(md).toContain('不参与预算判定与退出码');
    const bad = makeResult();
    bad.compare = { file: 'nope.json', error: 'file not found: nope.json' };
    const mdBad = renderReport(bad);
    expect(mdBad).toContain('## 与上次对比（--compare）');
    expect(mdBad).toContain('上次结果读取失败（忽略，仅信息展示）：file not found: nope.json');
  });
});
