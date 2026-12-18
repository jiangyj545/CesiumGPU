import { describe, expect, it } from 'vitest';
import { aggregateRepeats, buildEnv, evaluateSceneBudget, summarizeCheck } from '../../scripts/bench/lib/schema.mjs';
import { renderReport } from '../../scripts/bench/lib/report.mjs';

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
