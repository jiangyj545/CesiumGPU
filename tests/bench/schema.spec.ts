import { describe, expect, it } from 'vitest';
import {
  aggregateRepeats, buildBaselineEntry, buildEnv, computeExitCode, emptySceneEntry, evaluateSceneBudget, getByPath,
  makeGpuFingerprint, summarizeCheck, summarizeRepeat, validateResult, validateSceneRegistry,
} from '../../scripts/bench/lib/schema.mjs';

const CLEAN = { chromeExited: true, chromeProcessesRemaining: 0, processScanSkipped: false, killErrors: [], viteExited: true, profileRemoved: true };

function details(over = {}) {
  return {
    gpuMs: [4, 4, 5, 6, 5],
    cpuMs: [1, 1.2, 1.1, 1.0, 0.9],
    frameMs: [16, 16.5, 16.2, 16.1, 16.4],
    timingSource: 'timestamp-query',
    load: { ms: 1000, readyCriterion: 'drawn>0' },
    workload: { tiles: 160, drawnTiles: 42 },
    probes: { nonBgRatio: 0.5, variance: 500, points: [], pageErrors: [], cdpErrors: [] },
    state: { width: 1280, height: 720 },
    cleanup: { ...CLEAN },
    ...over,
  };
}

const BUDGETS = {
  defaults: { minValidSamples: 1, maxBaselineSpreadPct: 25, probes: { nonBgRatioMin: 0.05, varianceMin: 100 } },
  scenes: { demo: { probes: { nonBgRatioMin: 0.05, varianceMin: 100 } } },
};
const SESSION_ENV = {
  browser: 'Chrome/158.0.0.0', browserMajor: 158, browserPath: 'C:/chrome.exe',
  adapter: { vendor: 'nvidia', architecture: 'blackwell', device: '', description: 'NVIDIA GeForce RTX 5090',
    timestampQuery: true, maxStorageBufferBindingSize: 134217728, maxTextureDimension2D: 32768 },
  viewport: { width: 1280, height: 720, dpr: 1, canvasWidth: 1280, canvasHeight: 720 },
};

function validResult() {
  const entries = aggregateRepeats('demo', [details()], { budgetKey: 'demo', config: { warmupFrames: 120, sampleFrames: 300, repeat: 1 } });
  entries[0].budget = evaluateSceneBudget(entries[0], { budgets: BUDGETS, baselines: {}, gpuFingerprint: 'nvidia-blackwell-chrome158-1280x720', check: true }).budget;
  return {
    schemaVersion: 1,
    runId: '20261218-153000',
    startedAt: '2026-12-18T07:30:00.000Z',
    durationMs: 1234,
    git: { commit: '136ca3a', dirty: false },
    env: buildEnv(SESSION_ENV, { repoRoot: process.cwd(), viteVersion: '5.4.21' }),
    scenes: entries,
    comparisons: [],
    check: summarizeCheck(entries, ['baseline-missing:x']),
  };
}

describe('bench/lib/schema：环境与指纹', () => {
  it('makeGpuFingerprint = vendor-architecture-chrome<major>-WxH；无 adapter 用 unknown 占位（永不为 null）', () => {
    expect(makeGpuFingerprint({ adapter: { vendor: 'nvidia', architecture: 'blackwell' }, browser: 'Chrome/158.0.1', viewport: { width: 1280, height: 720 } }))
      .toBe('nvidia-blackwell-chrome158-1280x720');
    expect(makeGpuFingerprint({ adapter: { vendor: 'Intel(R) Corp.', architecture: '' }, browserMajor: 131, viewport: { width: 800, height: 600 } }))
      .toBe('intel-r-corp-unknown-chrome131-800x600');
    expect(makeGpuFingerprint({})).toBe('unknown-unknown-chromeunknown-1280x720');
    expect(makeGpuFingerprint({ adapter: { vendor: 'amd' }, browser: 'Edg/158.1.2' })).toContain('chrome158-1280x720');
  });

  it('buildEnv：node/os/cpu/vite/browser/adapter/viewport/指纹齐全；缺 adapter 时指纹回退非 null', () => {
    const env = buildEnv(SESSION_ENV, { repoRoot: process.cwd(), viteVersion: '5.4.21' });
    expect(env.node).toMatch(/^v\d+/);
    expect(env.os).toMatch(/^(win32|darwin|linux) /);
    expect(env.cpu).toContain('/');
    expect(env.vite).toBe('5.4.21');
    expect(env.browser).toBe('Chrome/158.0.0.0');
    expect(env.adapter.timestampQuery).toBe(true);
    expect(env.viewport).toEqual({ width: 1280, height: 720, dpr: 1, canvasWidth: 1280, canvasHeight: 720 });
    expect(env.gpuFingerprint).toBe('nvidia-blackwell-chrome158-1280x720');
    // adapter 探针失败（或有浏览器无 adapter）：仍给非 null 指纹，--check / --write-baseline 有键可用
    const noAdapter = buildEnv({ browser: 'Chrome/158.0.0.0', browserMajor: 158 }, { repoRoot: process.cwd(), viteVersion: null });
    expect(noAdapter.adapter).toBeNull();
    expect(noAdapter.gpuFingerprint).toBe('unknown-unknown-chrome158-1280x720');
    const empty = buildEnv({}, { repoRoot: process.cwd(), viteVersion: null });
    expect(empty.adapter).toBeNull();
    expect(empty.browser).toBeNull();
    expect(empty.gpuFingerprint).toBe('unknown-unknown-chromeunknown-1280x720');
    expect(empty.viewport.width).toBe(1280);
    // CDP 视口 override 状态透传（true/false/null）
    expect(env.viewportOverride).toBeNull();
    expect(buildEnv({ ...SESSION_ENV, viewportOverride: true }, { repoRoot: process.cwd(), viteVersion: '5.4.21' }).viewportOverride).toBe(true);
    expect(buildEnv({ ...SESSION_ENV, viewportOverride: false }, { repoRoot: process.cwd(), viteVersion: '5.4.21' }).viewportOverride).toBe(false);
  });

  it('getByPath 读点路径', () => {
    expect(getByPath({ a: { b: 3 } }, 'a.b')).toBe(3);
    expect(getByPath({ a: null }, 'a.b')).toBeNull();
    expect(getByPath(null, 'a')).toBeNull();
    expect(getByPath({ a: { b: undefined } }, 'a.b')).toBeNull();
  });
});

describe('bench/lib/schema：repeat 聚合', () => {
  it('summarizeRepeat：gpu/cpu/frame 分位、fps 由 frame 中位推算、load/probes/state 归一', () => {
    const s = summarizeRepeat(details());
    expect(s.gpu.samples).toBe(5);
    expect(s.gpu.medianMs).toBe(5);
    expect(s.gpu.minMs).toBe(4);
    expect(s.gpu.maxMs).toBe(6);
    expect(s.cpu.medianMs).toBe(1);
    expect(s.frame.source).toBe('rAF');
    expect(s.fps).toBeCloseTo(1000 / 16.2, 8);
    expect(s.load).toEqual({ ms: 1000, readyCriterion: 'drawn>0' });
    expect(s.state).toMatchObject({ width: 1280, height: 720, autoQuality: false, taa: false, postProcess: false, shadows: false });
    expect(s.gpuFallbackReason).toBeNull();
  });

  it('timingSource=raf-fallback / 无 gpuMs → gpu=null 且给出回退原因', () => {
    const a = summarizeRepeat(details({ timingSource: 'raf-fallback', gpuFallbackReason: 'timestamp-zero' }));
    expect(a.gpu).toBeNull();
    expect(a.gpuFallbackReason).toBe('timestamp-zero');
    const b = summarizeRepeat(details({ gpuMs: null }));
    expect(b.gpu).toBeNull();
    expect(b.gpuFallbackReason).toBe('gpu-timing-unavailable');
    const c = summarizeRepeat(details({ gpuMs: [NaN, NaN] }));
    expect(c.gpu).toBeNull();
    expect(c.gpuFallbackReason).toBe('no-valid-gpu-samples');
  });

  it('aggregateRepeats：跨 repeat 各统计取中位、repeatValues 记每次判定值、探针取最差、错误去重合并', () => {
    const [e] = aggregateRepeats('demo', [
      details({ gpuMs: [2, 2, 2], cpuMs: [1, 1], frameMs: [10, 10], load: { ms: 900 }, probes: { nonBgRatio: 0.4, variance: 300, pageErrors: ['e1'], cdpErrors: ['c1'] } }),
      details({ gpuMs: [4, 4, 4], cpuMs: [3, 3], frameMs: [20, 20], load: { ms: 1100 }, probes: { nonBgRatio: 0.6, variance: 700, pageErrors: ['e1', 'e2'], cdpErrors: [] } }),
    ], { budgetKey: 'demo', config: { warmupFrames: 120, sampleFrames: 300, repeat: 2 }, durationMs: 55 });
    expect(e.name).toBe('demo');
    expect(e.budgetKey).toBe('demo');
    expect(e.ok).toBe(true);
    expect(e.durationMs).toBe(55);
    expect(e.config).toEqual({ warmupFrames: 120, sampleFrames: 300, repeat: 2 });
    expect(e.metrics.gpu.medianMs).toBe(3);
    expect(e.metrics.cpu.medianMs).toBe(2);
    expect(e.metrics.frame.medianMs).toBe(15);
    expect(e.metrics.timingSource).toBe('timestamp-query');
    expect(e.load.ms).toBe(1000);
    expect(e.probes.nonBgRatio).toBe(0.4);
    expect(e.probes.variance).toBe(300);
    expect(e.probes.pageErrors).toEqual(['e1', 'e2']);
    expect(e.probes.cdpErrors).toEqual(['c1']);
    expect(e.repeatCount).toBe(2);
    expect(e.repeatValues['gpu.medianMs']).toEqual([2, 4]);
    expect(e.repeatValues['load.ms']).toEqual([900, 1100]);
    expect(e.cleanup).toEqual(CLEAN);
  });

  it('任一 repeat GPU 回退 → 聚合 gpu=null、timingSource=raf-fallback；不干净 cleanup 优先保留', () => {
    const [e] = aggregateRepeats('demo', [
      details(),
      details({ timingSource: 'raf-fallback', gpuFallbackReason: 'gpu>frame*1.5+0.5', cleanup: { ...CLEAN, chromeProcessesRemaining: 2 } }),
    ]);
    expect(e.metrics.gpu).toBeNull();
    expect(e.metrics.timingSource).toBe('raf-fallback');
    expect(e.metrics.gpuFallbackReason).toBe('gpu>frame*1.5+0.5');
    expect(e.cleanup.chromeProcessesRemaining).toBe(2);
  });

  it('variants：每变体一条、名字与 budgetKey 带后缀；外层 lod/fixture 透传到各变体', () => {
    const entries = aggregateRepeats('splats', [
      { variants: { static: details({ gpuMs: [1] }), orbit: details({ gpuMs: [3] }) }, lod: { supported: true }, fixture: { dir: 'x' } },
      { variants: { static: details({ gpuMs: [2] }), orbit: details({ gpuMs: [4] }) }, lod: { supported: true }, fixture: { dir: 'x' } },
    ], { budgetKey: 'splats', config: { warmupFrames: 120, sampleFrames: 300, repeat: 2 } });
    expect(entries.map((x) => x.name)).toEqual(['splats:static', 'splats:orbit']);
    expect(entries[0].budgetKey).toBe('splats:static');
    expect(entries[0].metrics.gpu.medianMs).toBe(1.5);
    expect(entries[1].metrics.gpu.medianMs).toBe(3.5);
    expect(entries[0].lod).toEqual({ supported: true });
    expect(entries[0].fixture).toEqual({ dir: 'x' });
  });

  it('无 details → ok:false 条目；emptySceneEntry 骨架字段齐', () => {
    const [e] = aggregateRepeats('demo', [], { budgetKey: 'demo' });
    expect(e.ok).toBe(false);
    expect(e.error).toBe('no-repeat-details');
    const s = emptySceneEntry('x', { skipped: true, skipReason: 'fixture-missing' });
    expect(s.ok).toBe(true);
    expect(s.skipped).toBe(true);
    expect(s.metrics.gpu).toBeNull();
    expect(s.cleanup).toBeNull();
  });

  it('H2 gpuMs 不可信护栏：全 0 / 过半 ≤0 / 中位 > max(frame×1.5+0.5, 50ms) → raf-fallback；GPU-bound（1ms > frame 0.2ms 但 ≤50ms）不误判', () => {
    const zeros = summarizeRepeat(details({ gpuMs: [0, 0, 0, 0], frameMs: [16, 16, 16] }));
    expect(zeros.gpu).toBeNull();
    expect(zeros.gpuFallbackReason).toBe('implausible-gpu-samples');
    const mostlyZero = summarizeRepeat(details({ gpuMs: [0, 0, 0, 5], frameMs: [16, 16, 16] }));
    expect(mostlyZero.gpu).toBeNull();
    expect(mostlyZero.gpuFallbackReason).toBe('implausible-gpu-samples');
    // 100 > max(16 × 1.5 + 0.5 = 24.5, 50) → 离谱
    const tooSlow = summarizeRepeat(details({ gpuMs: [100, 100, 100], frameMs: [16, 16, 16] }));
    expect(tooSlow.gpu).toBeNull();
    expect(tooSlow.gpuFallbackReason).toBe('implausible-gpu-samples');
    // 30 > 24.5 但 ≤ 50ms 下限 → 不判离谱（防无节流 GPU-bound 误伤）
    const belowFloor = summarizeRepeat(details({ gpuMs: [30, 30, 30], frameMs: [16, 16, 16] }));
    expect(belowFloor.gpu).not.toBeNull();
    expect(belowFloor.gpu && belowFloor.gpu.medianMs).toBe(30);
    // 无节流 GPU-bound：gpu 1.0ms > frame 0.2ms（0.2×1.5+0.5 = 0.8）但 ≤ 50ms → 正常保留
    const gpuBound = summarizeRepeat(details({ gpuMs: [1, 1, 1], frameMs: [0.2, 0.2, 0.2] }));
    expect(gpuBound.gpu).not.toBeNull();
    expect(gpuBound.gpu && gpuBound.gpu.medianMs).toBe(1);
    expect(gpuBound.gpuFallbackReason).toBeNull();
    // 正常值：保留 gpu 样本
    const ok = summarizeRepeat(details({ gpuMs: [4, 5, 6], frameMs: [16, 16, 16] }));
    expect(ok.gpu).not.toBeNull();
    expect(ok.gpu && ok.gpu.medianMs).toBe(5);
    expect(ok.gpuFallbackReason).toBeNull();
    // 边界：零点占比 1/3（≤50%）且中位合理 → 保留
    const oneZero = summarizeRepeat(details({ gpuMs: [0, 4, 5], frameMs: [16, 16, 16] }));
    expect(oneZero.gpu).not.toBeNull();
    expect(oneZero.gpuFallbackReason).toBeNull();
    // 预算层：不可信 → gpu.timing 硬失败（红）；正常 → pass（绿）
    const bad = aggregateRepeats('demo', [details({ gpuMs: [0, 0, 0], frameMs: [16, 16] })], { budgetKey: 'demo' })[0];
    bad.budget = evaluateSceneBudget(bad, { budgets: BUDGETS, baselines: {}, check: false }).budget;
    const badCheck = bad.budget.checks.find((c) => c.metric === 'gpu.timing');
    expect(badCheck && badCheck.verdict).toBe('fail');
    expect(badCheck && badCheck.reason).toBe('implausible-gpu-samples');
    expect(bad.budget.verdict).toBe('fail');
    const good = aggregateRepeats('demo', [details({ gpuMs: [4, 5, 6], frameMs: [16, 16] })], { budgetKey: 'demo' })[0];
    good.budget = evaluateSceneBudget(good, { budgets: BUDGETS, baselines: {}, check: false }).budget;
    expect(good.budget.checks.some((c) => c.metric === 'gpu.timing')).toBe(false);
    expect(good.budget.verdict).toBe('pass');
    // 跨 repeat 聚合：任一 repeat 不可信 → 整场 raf-fallback
    const [agg] = aggregateRepeats('demo', [
      details({ gpuMs: [4, 5], frameMs: [16, 16] }),
      details({ gpuMs: [0, 0], frameMs: [16, 16] }),
    ], { budgetKey: 'demo' });
    expect(agg.metrics.gpu).toBeNull();
    expect(agg.metrics.timingSource).toBe('raf-fallback');
    expect(agg.metrics.gpuFallbackReason).toBe('implausible-gpu-samples');
  });

  it('buildBaselineEntry：指标中位值 + 按指标 spreadPct + 兼容字段 p95SpreadPct（各指标最大）', () => {
    const [e] = aggregateRepeats('demo', [
      details({ gpuMs: [2], load: { ms: 1000 } }),
      details({ gpuMs: [4], load: { ms: 1000 } }),
    ], { budgetKey: 'demo' });
    const b = buildBaselineEntry(e);
    expect(b['gpu.medianMs']).toBe(3);
    expect(b['cpu.medianMs']).toBe(1);
    expect(b['load.ms']).toBe(1000);
    expect(b.spreadPct['gpu.medianMs']).toBeCloseTo(66.6667, 3);
    expect(b.spreadPct['gpu.p95Ms']).toBeCloseTo(66.6667, 3);
    expect(b.spreadPct['load.ms']).toBe(0);
    expect(b.spreadPct['cpu.medianMs']).toBe(0);
    // gpu.medianMs 两 run 2→4：spread = (4-2)/3 × 100 = 66.7；load 两 run 相同 = 0 → 兼容字段取最大
    expect(b.p95SpreadPct).toBeCloseTo(66.6667, 3);
  });

  it('W4 硬指标进门禁：基线写入 cpu.p95Ms / frame.p95Ms（含 spread），limits 与 regression 对两者生效（超限 fail、达标 pass）', () => {
    // 红-proof 变异点：REPEAT_VALUE_METRICS / repeatMetricValue 去掉 cpu.p95Ms → repeatValues 缺键、spread 为 0，红；
    //                 buildBaselineEntry 不写 cpu.p95Ms → 回归判定变 skip（baseline-metric-missing），红。
    const fp = 'nvidia-blackwell-chrome158-1280x720';
    const [ok] = aggregateRepeats('demo', [
      details({ cpuMs: [0.2, 0.2, 0.2, 0.5], frameMs: [0.3, 0.3, 0.3, 1.0] }),
      details({ cpuMs: [0.2, 0.2, 0.2, 0.7], frameMs: [0.3, 0.3, 0.3, 1.4] }),
    ], { budgetKey: 'demo' });
    // repeatValues 逐次记录（n=4 → nearest-rank p95 = 第 4 个 = 最大值）
    expect(ok.repeatValues['cpu.p95Ms']).toEqual([0.5, 0.7]);
    expect(ok.repeatValues['frame.p95Ms']).toEqual([1.0, 1.4]);
    const b = buildBaselineEntry(ok);
    expect(b['cpu.p95Ms']).toBeCloseTo(0.6, 6);
    expect(b['frame.p95Ms']).toBeCloseTo(1.2, 6);
    expect(b.spreadPct['cpu.p95Ms']).toBeCloseTo(33.3333, 3); // (0.7-0.5)/0.6
    expect(b.spreadPct['frame.p95Ms']).toBeCloseTo(33.3333, 3); // (1.4-1.0)/1.2
    const budgets = {
      defaults: { minValidSamples: 1, maxBaselineSpreadPct: 50 },
      referenceMachine: { gpuFingerprintPrefix: 'nvidia-', browserMajor: 158 },
      scenes: {
        demo: {
          limits: { 'cpu.p95Ms': { max: 0.6 }, 'frame.p95Ms': { max: 1.2 } },
          regression: { 'cpu.p95Ms': { pct: 25, minAbsMs: 0.15 }, 'frame.p95Ms': { pct: 25, minAbsMs: 0.2 } },
        },
      },
    };
    const baselines = { [fp]: { demo: b } };
    const limitOf = (budget, metric) => budget.checks.find((c) => c.metric === metric && c.kind === 'limit');
    const regOf = (budget, metric) => budget.checks.find((c) => c.metric === metric && c.kind === 'regression');
    const pass = evaluateSceneBudget(ok, { budgets, baselines, gpuFingerprint: fp, check: true }).budget;
    expect(limitOf(pass, 'cpu.p95Ms').verdict).toBe('pass');
    expect(limitOf(pass, 'frame.p95Ms').verdict).toBe('pass');
    expect(regOf(pass, 'cpu.p95Ms').verdict).toBe('pass');
    expect(pass.verdict).toBe('pass');
    // 超限：cpu.p95Ms 0.9 > 0.6、frame.p95Ms 2.0 > 1.2 → 两条 limit 都 fail，且相对回归也判到（非 skip）
    const [over] = aggregateRepeats('demo', [details({ cpuMs: [0.2, 0.2, 0.2, 0.9], frameMs: [0.3, 0.3, 0.3, 2.0] })], { budgetKey: 'demo' });
    const fail = evaluateSceneBudget(over, { budgets, baselines, gpuFingerprint: fp, check: true }).budget;
    expect(limitOf(fail, 'cpu.p95Ms').verdict).toBe('fail');
    expect(limitOf(fail, 'frame.p95Ms').verdict).toBe('fail');
    expect(regOf(fail, 'cpu.p95Ms').verdict).toBe('fail');
    expect(regOf(fail, 'frame.p95Ms').verdict).toBe('fail');
    expect(fail.verdict).toBe('fail');
  });

  it('采样窗兜底触顶 → 进 check warnings：capped（采样 200000 rAF / 60 s）与 warmupCapped（预热 30 s）；正常窗不告警', () => {
    // 红-proof 变异点：删掉 evaluateSceneBudget 里 capped / warmupCapped 两个分支 → warnings 缺该条，红。
    const swState = (samplingWindow) => ({ state: { width: 1280, height: 720, samplingWindow } });
    const [capped] = aggregateRepeats('demo', [details(swState({ targetRenderedFrames: 300, renderedFrames: 60, rafFrames: 200000, capped: true, warmupCapped: false }))], { budgetKey: 'demo' });
    const r1 = evaluateSceneBudget(capped, { budgets: BUDGETS, baselines: {}, check: false });
    expect(r1.warnings).toContain('sampling-window-capped:demo');
    expect(r1.warnings).not.toContain('sampling-warmup-capped:demo');
    const [warm] = aggregateRepeats('demo', [details(swState({ targetRenderedFrames: 300, renderedFrames: 300, rafFrames: 900, capped: false, warmupCapped: true }))], { budgetKey: 'demo' });
    const r2 = evaluateSceneBudget(warm, { budgets: BUDGETS, baselines: {}, check: false });
    expect(r2.warnings).toContain('sampling-warmup-capped:demo');
    expect(r2.warnings).not.toContain('sampling-window-capped:demo');
    const [normal] = aggregateRepeats('demo', [details(swState({ targetRenderedFrames: 300, renderedFrames: 300, rafFrames: 900, capped: false, warmupCapped: false }))], { budgetKey: 'demo' });
    const r3 = evaluateSceneBudget(normal, { budgets: BUDGETS, baselines: {}, check: false });
    expect(r3.warnings.some((w) => w.startsWith('sampling-'))).toBe(false);
    expect(r3.budget.verdict).toBe('pass');
  });
});

describe('bench/lib/schema：结构校验与注册表', () => {
  it('合法样例通过 validateResult', () => {
    const v = validateResult(validResult());
    expect(v.errors).toEqual([]);
    expect(v.ok).toBe(true);
  });

  it('缺字段 / 错类型 / 非法 verdict 被拒并报路径', () => {
    const r = validResult();
    delete (r.env as Record<string, unknown>).adapter;
    r.scenes[0].metrics.cpu.medianMs = 'x';
    r.scenes[0].budget.verdict = 'weird';
    const v = validateResult(r);
    expect(v.ok).toBe(false);
    expect(v.errors.some((e) => e.startsWith('env.adapter'))).toBe(true);
    expect(v.errors.some((e) => e.startsWith('scenes[0].metrics.cpu.medianMs'))).toBe(true);
    expect(v.errors.some((e) => e.startsWith('scenes[0].budget.verdict'))).toBe(true);
    expect(validateResult({ ...validResult(), schemaVersion: 2 }).ok).toBe(false);
    expect(validateResult({ ...validResult(), startedAt: 'not-a-date' }).ok).toBe(false);
    expect(validateResult(null).ok).toBe(false);
  });

  it('adapter=null / cleanup=null（无 GPU、未开会话）仍是合法结构', () => {
    const r = validResult();
    r.env = buildEnv({}, { repoRoot: process.cwd(), viteVersion: null });
    r.scenes = [];
    r.check = summarizeCheck([], []);
    expect(validateResult(r).ok).toBe(true);
    const s = emptySceneEntry('x');
    s.budget = evaluateSceneBudget(s, { budgets: BUDGETS, check: false }).budget;
    expect(s.cleanup).toBeNull();
    expect(validateResult({ ...validResult(), scenes: [s], check: summarizeCheck([s]) }).ok).toBe(true);
  });

  it('失败路径 result：场景 ok:false 且缺 metrics → summarize/validate 通过，durationMs 规范化，退出码语义正确', () => {
    // 模拟 run.mjs 失败路径：场景 run 返回 ok:false、无 details；时长传入 NaN（坏值）
    const [failed] = aggregateRepeats('demo', [], { budgetKey: 'demo', config: { warmupFrames: 120, sampleFrames: 300, repeat: 1 }, durationMs: Number.NaN });
    failed.ok = false;
    failed.error = 'waiting ready timeout';
    expect(failed.durationMs).toBe(0);
    failed.budget = evaluateSceneBudget(failed, {
      budgets: BUDGETS, baselines: {}, gpuFingerprint: 'unknown-unknown-chromeunknown-1280x720', check: true,
    }).budget;
    const entries = [failed];
    const result = {
      schemaVersion: 1, runId: '20261218-153000', startedAt: '2026-12-18T07:30:00.000Z', durationMs: 0,
      git: { commit: 'x', dirty: false },
      env: buildEnv({}, { repoRoot: process.cwd(), viteVersion: '5.4.21' }),
      scenes: entries, comparisons: [], check: summarizeCheck(entries, []),
    };
    const v = validateResult(result);
    expect(v.errors).toEqual([]);
    expect(v.ok).toBe(true);
    expect(result.check.ok).toBe(false);
    // 退出码语义：场景失败 → 1；场景失败 + schema 校验失败仍 1（不升级 2）；零场景结果 + 校验失败 → 2；环境不可用优先 3；全过 0
    expect(computeExitCode({ envUnavailable: false, okSceneCount: 0, sceneCount: 1, checkOk: result.check.ok, validationOk: true })).toBe(1);
    expect(computeExitCode({ envUnavailable: false, okSceneCount: 0, sceneCount: 1, checkOk: false, validationOk: false })).toBe(1);
    expect(computeExitCode({ envUnavailable: false, okSceneCount: 0, sceneCount: 0, checkOk: true, validationOk: false })).toBe(2);
    expect(computeExitCode({ envUnavailable: true, okSceneCount: 0, sceneCount: 1, checkOk: false, validationOk: true })).toBe(3);
    // 有场景成功则不算环境不可用：另一场景失败 → 1；全过 → 0
    expect(computeExitCode({ envUnavailable: true, okSceneCount: 1, sceneCount: 2, checkOk: false, validationOk: true })).toBe(1);
    expect(computeExitCode({ envUnavailable: true, okSceneCount: 1, sceneCount: 1, checkOk: true, validationOk: true })).toBe(0);
    expect(computeExitCode({ envUnavailable: false, okSceneCount: 1, sceneCount: 1, checkOk: true, validationOk: true })).toBe(0);
  });

  it('aggregateRepeats：durationMs 为 NaN / 负数 / undefined 时规范化为 0', () => {
    const [a] = aggregateRepeats('demo', [details()], { budgetKey: 'demo', durationMs: Number.NaN });
    expect(a.durationMs).toBe(0);
    const [b] = aggregateRepeats('demo', [details()], { budgetKey: 'demo', durationMs: -100 });
    expect(b.durationMs).toBe(0);
    const [c] = aggregateRepeats('demo', [details()], { budgetKey: 'demo', durationMs: 12.7 });
    expect(c.durationMs).toBe(12.7);
  });

  it('validateSceneRegistry：名字唯一、requires/run 为函数、budgetKey 须登记', () => {
    const good = [
      { name: 'a', budgetKey: 'demo', requires: () => ({ ok: true }), run: async () => ({ ok: true }) },
      { name: 'b', budgetKey: 'demo', requires: () => ({ ok: true }), run: async () => ({ ok: true }) },
    ];
    expect(validateSceneRegistry(good, BUDGETS, { requireBudget: true }).ok).toBe(true);
    const bad = validateSceneRegistry([
      { name: 'a', requires: () => ({ ok: true }), run: async () => ({ ok: true }) },
      { name: 'a' },
      { name: 'c', requires: () => ({ ok: true }), run: async () => ({ ok: true }) },
    ], BUDGETS, { requireBudget: true });
    expect(bad.ok).toBe(false);
    expect(bad.errors.some((e) => e.includes('重复的场景名'))).toBe(true);
    expect(bad.errors.some((e) => e.includes('scenes[1].requires'))).toBe(true);
    expect(bad.errors.some((e) => e.includes('scenes[1].run'))).toBe(true);
    expect(bad.errors.some((e) => e.includes('"c" 未登记'))).toBe(true);
    expect(validateSceneRegistry('nope').ok).toBe(false);
  });
});
