import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { aggregateRepeats, evaluateSceneBudget, resolveMinValidSamples, summarizeCheck } from '../../scripts/bench/lib/schema.mjs';

/**
 * 预算判定红绿（设计稿 §4）：固定 result × budgets / baselines 夹具 → pass / 回归失败 / 绝对上限失败 /
 * 机器不匹配 warning / 缺基线 + --require-baseline 失败 / 噪声护栏降 warning / 硬失败（cleanup、探针、样本、回退、错误）。
 */
const CLEAN = { chromeExited: true, chromeProcessesRemaining: 0, processScanSkipped: false, killErrors: [], viteExited: true, profileRemoved: true };
const FP = 'nvidia-blackwell-chrome158-1280x720';
const OTHER_FP = 'amd-gfx-chrome158-1280x720';

const BUDGETS = {
  referenceMachine: { gpuFingerprintPrefix: 'nvidia-', browserMajor: 158 },
  defaults: { minValidSamples: 60, maxBaselineSpreadPct: 25, probes: { nonBgRatioMin: 0.05, varianceMin: 100 } },
  scenes: {
    demo: {
      limits: { 'gpu.medianMs': { max: 20 }, 'load.ms': { max: 5000 }, 'gpu.p95Ms': { max: null } },
      regression: {
        'gpu.medianMs': { pct: 20, minAbsMs: 0.3 },
        'gpu.p95Ms': { pct: 30, minAbsMs: 0.5 },
        'cpu.medianMs': { pct: 25, minAbsMs: 0.3 },
        'load.ms': { pct: 35, minAbsMs: 150 },
      },
      probes: { nonBgRatioMin: 0.05, varianceMin: 100 },
    },
  },
};

const N = 100;
const seq = (v, n = N) => new Array(n).fill(v);

function scene(over = {}) {
  const base = {
    gpuMs: seq(5), cpuMs: seq(1), frameMs: seq(16.5), timingSource: 'timestamp-query',
    load: { ms: 1000, readyCriterion: 'drawn>0' },
    probes: { nonBgRatio: 0.5, variance: 500, points: [], pageErrors: [], cdpErrors: [] },
    state: {}, cleanup: { ...CLEAN },
    ...over,
  };
  const [e] = aggregateRepeats('demo', [base], { budgetKey: 'demo', config: { warmupFrames: 120, sampleFrames: 300, repeat: 1 } });
  return e;
}

const BASELINE = { 'gpu.medianMs': 5, 'gpu.p95Ms': 5, 'cpu.medianMs': 1, 'load.ms': 1000, p95SpreadPct: 4 };
const evalBudget = (s, { budgets = BUDGETS, baselines = { [FP]: { demo: BASELINE } }, fp = FP, check = true, requireBaseline = false } = {}) =>
  evaluateSceneBudget(s, { budgets, baselines, gpuFingerprint: fp, check, requireBaseline });

const checkOf = (budget, metric) => budget.checks.find((c) => c.metric === metric);

describe('预算判定：绿', () => {
  it('collect 模式（无 --check）：只做硬检查，不碰回归 / 上限', () => {
    const { budget, warnings } = evalBudget(scene(), { check: false });
    expect(budget.verdict).toBe('pass');
    expect(budget.checkMode).toBe('collect');
    expect(budget.checks.every((c) => c.kind === 'hard')).toBe(true);
    expect(budget.checks.every((c) => c.verdict === 'pass')).toBe(true);
    expect(warnings).toEqual([]);
  });

  it('check + 机器匹配 + 基线持平 → 全 pass，含回归与上限检查项', () => {
    const { budget } = evalBudget(scene());
    expect(budget.verdict).toBe('pass');
    expect(budget.applied).toBe(true);
    expect(budget.machineMatch).toBe(true);
    expect(budget.matchedBudgetKey).toBe('demo');
    const reg = checkOf(budget, 'gpu.medianMs');
    expect(reg.kind).toBe('regression');
    expect(reg.value).toBe(5);
    expect(reg.baseline).toBe(5);
    expect(reg.regressionPct).toBe(20);
    expect(reg.verdict).toBe('pass');
    const limits = budget.checks.filter((c) => c.kind === 'limit');
    expect(limits.map((c) => c.metric).sort()).toEqual(['gpu.medianMs', 'load.ms']); // max:null 的 gpu.p95Ms 不判
    expect(limits.every((c) => c.verdict === 'pass')).toBe(true);
    expect(budget.warnings).toEqual([]);
  });

  it('小幅抬升在容差内不判回归（pct 20% 或 minAbsMs 0.3 任一不满足即 pass）', () => {
    // 5 → 5.5：+10% < 20% → pass
    expect(checkOf(evalBudget(scene({ gpuMs: seq(5.5) })).budget, 'gpu.medianMs').verdict).toBe('pass');
    // 0 → 0.2：+∞ 但 Δ 0.2 ≤ minAbsMs 0.3 → pass
    const b = evalBudget(scene({ gpuMs: seq(0.2) }), { baselines: { [FP]: { demo: { ...BASELINE, 'gpu.medianMs': 0 } } } });
    expect(checkOf(b.budget, 'gpu.medianMs').verdict).toBe('pass');
  });
});

describe('预算判定：红', () => {
  it('相对回归：5 → 7（+40%，Δ 2 ms）→ gpu.medianMs 回归失败，整体 fail', () => {
    const { budget } = evalBudget(scene({ gpuMs: seq(7) }));
    const c = checkOf(budget, 'gpu.medianMs');
    expect(c.verdict).toBe('fail');
    expect(budget.verdict).toBe('fail');
  });

  it('绝对上限：指纹匹配时 gpu.medianMs 21 > max 20 → limit 失败（基线持平也拦）', () => {
    const { budget } = evalBudget(scene({ gpuMs: seq(21) }), {
      baselines: { [FP]: { demo: { ...BASELINE, 'gpu.medianMs': 21, 'gpu.p95Ms': 21 } } },
    });
    const lim = budget.checks.find((c) => c.metric === 'gpu.medianMs' && c.kind === 'limit');
    expect(lim && lim.verdict).toBe('fail');
    expect(budget.checks.find((c) => c.metric === 'gpu.medianMs' && c.kind === 'regression')?.verdict).toBe('pass');
    expect(budget.verdict).toBe('fail');
  });

  it('机器不匹配时绝对上限也不判（只告警 baseline-missing）', () => {
    const { budget, warnings } = evalBudget(scene({ gpuMs: seq(21) }), { baselines: {} });
    expect(budget.machineMatch).toBe(false);
    expect(budget.checks.some((c) => c.kind === 'limit')).toBe(false);
    expect(budget.verdict).toBe('pass');
    expect(warnings.some((w) => w.startsWith('baseline-missing'))).toBe(true);
  });

  it('cpu 回归：1 → 2（+100%）→ cpu.medianMs 失败', () => {
    const { budget } = evalBudget(scene({ cpuMs: seq(2) }));
    expect(checkOf(budget, 'cpu.medianMs').verdict).toBe('fail');
    expect(budget.verdict).toBe('fail');
  });

  it('机器不匹配：只告警 baseline-missing，verdict 仍 pass；--require-baseline → fail', () => {
    const warn = evalBudget(scene(), { fp: OTHER_FP });
    expect(warn.budget.machineMatch).toBe(false);
    expect(warn.budget.verdict).toBe('pass');
    expect(warn.budget.warnings.some((w) => w.startsWith(`baseline-missing:${OTHER_FP}`))).toBe(true);
    expect(warn.budget.checks.some((c) => c.kind === 'regression' || c.kind === 'limit')).toBe(false);

    const strict = evalBudget(scene(), { fp: OTHER_FP, requireBaseline: true });
    expect(strict.budget.verdict).toBe('fail');
    expect(checkOf(strict.budget, 'baseline').verdict).toBe('fail');
  });

  it('机器匹配但缺该场景基线：告警；--require-baseline → baseline.scene 失败', () => {
    const warn = evalBudget(scene(), { baselines: { [FP]: { other: BASELINE } } });
    expect(warn.budget.verdict).toBe('pass');
    expect(warn.budget.warnings.some((w) => w.startsWith('baseline-scene-missing'))).toBe(true);
    const strict = evalBudget(scene(), { baselines: { [FP]: { other: BASELINE } }, requireBaseline: true });
    expect(strict.budget.verdict).toBe('fail');
    expect(checkOf(strict.budget, 'baseline.scene').verdict).toBe('fail');
  });

  it('噪声护栏（旧基线单 p95SpreadPct 字段，兼容读取）：30 > 25 → 回归失败全降级为 warning，整体 pass', () => {
    const { budget, warnings } = evalBudget(scene({ gpuMs: seq(7) }), {
      baselines: { [FP]: { demo: { ...BASELINE, p95SpreadPct: 30 } } },
    });
    expect(checkOf(budget, 'gpu.medianMs').verdict).toBe('warn');
    expect(checkOf(budget, 'cpu.medianMs').verdict).toBe('pass');
    expect(budget.verdict).toBe('pass');
    expect(warnings.some((w) => w.startsWith('spread-guard:demo:gpu.medianMs'))).toBe(true);
  });

  it('噪声护栏按指标（spreadPct）：只降级离散度高的指标，其它回归指标照常 fail', () => {
    const { budget, warnings } = evalBudget(scene({ gpuMs: seq(7) }), {
      baselines: {
        [FP]: {
          demo: {
            ...BASELINE,
            spreadPct: { 'gpu.medianMs': 30, 'gpu.p95Ms': 4, 'cpu.medianMs': 4, 'load.ms': 4 },
          },
        },
      },
    });
    expect(checkOf(budget, 'gpu.medianMs').verdict).toBe('warn');
    expect(checkOf(budget, 'gpu.p95Ms').verdict).toBe('fail');
    expect(budget.verdict).toBe('fail');
    expect(warnings.some((w) => w.startsWith('spread-guard:demo:gpu.medianMs'))).toBe(true);
    expect(warnings.some((w) => w.startsWith('spread-guard:demo:gpu.p95Ms'))).toBe(false);
    const p95Check = budget.checks.find((c) => c.metric === 'gpu.p95Ms' && c.kind === 'regression');
    expect(p95Check?.baselineSpreadPct).toBe(4);
  });

  it('referenceMachine：非参考机（前缀 / 浏览器主版本不符）跳过 limits.max 并告警，回归仍判；参考机才生效', () => {
    const base = { ...BASELINE, 'gpu.medianMs': 21, 'gpu.p95Ms': 21 };
    // 非 nvidia 前缀
    const fp = 'amd-gfx-chrome158-1280x720';
    const r1 = evalBudget(scene({ gpuMs: seq(21) }), { fp, baselines: { [fp]: { demo: base } } });
    expect(r1.budget.machineMatch).toBe(true);
    expect(r1.budget.checks.some((c) => c.kind === 'limit')).toBe(false);
    expect(r1.budget.verdict).toBe('pass');
    expect(r1.warnings.some((w) => w.startsWith('limits-skipped-nonreference:demo'))).toBe(true);
    // nvidia 但浏览器主版本不符（158 → 131）
    const fp2 = 'nvidia-blackwell-chrome131-1280x720';
    const r2 = evalBudget(scene({ gpuMs: seq(21) }), { fp: fp2, baselines: { [fp2]: { demo: base } } });
    expect(r2.budget.checks.some((c) => c.kind === 'limit')).toBe(false);
    expect(r2.warnings.some((w) => w.startsWith('limits-skipped-nonreference:demo'))).toBe(true);
    // 参考机（nvidia + chrome158）→ limits 生效：21 > max 20 → fail
    const r3 = evalBudget(scene({ gpuMs: seq(21) }), { baselines: { [FP]: { demo: base } } });
    expect(r3.budget.checks.some((c) => c.kind === 'limit' && c.verdict === 'fail')).toBe(true);
    expect(r3.budget.verdict).toBe('fail');
    expect(r3.warnings.some((w) => w.startsWith('limits-skipped-nonreference'))).toBe(false);
  });

  it('变体条目：预算配置可回退到基场景，但基线只认自己的键（不拿 static 基线比 orbit）', () => {
    const s = scene({ gpuMs: seq(25) });
    s.name = 'demo:orbit';
    s.budgetKey = 'demo:orbit';
    const { budget, warnings } = evaluateSceneBudget(s, {
      budgets: BUDGETS, baselines: { [FP]: { demo: BASELINE } }, gpuFingerprint: FP, check: true,
      keys: ['demo:orbit', 'demo'], baselineKeys: ['demo:orbit'],
    });
    expect(budget.matchedBudgetKey).toBe('demo');
    expect(budget.machineMatch).toBe(true);
    expect(warnings.some((w) => w.startsWith('baseline-scene-missing:'))).toBe(true);
    expect(budget.checks.some((c) => c.kind === 'limit' || c.kind === 'regression')).toBe(false);
    expect(budget.verdict).toBe('pass');
  });

  it('硬失败（任何机器、任何模式）：cleanup 不净', () => {
    for (const check of [false, true]) {
      const { budget } = evalBudget(scene({ cleanup: { ...CLEAN, chromeProcessesRemaining: 1 } }), { check, baselines: {} });
      expect(checkOf(budget, 'cleanup').verdict).toBe('fail');
      expect(budget.verdict).toBe('fail');
    }
  });

  it('硬失败：像素探针低于阈值 / 缺失 / 中途采样点不达标', () => {
    expect(checkOf(evalBudget(scene({ probes: { nonBgRatio: 0.01, variance: 500 } })).budget, 'probes.nonBgRatio').verdict).toBe('fail');
    expect(checkOf(evalBudget(scene({ probes: { nonBgRatio: 0.5, variance: 50 } })).budget, 'probes.variance').verdict).toBe('fail');
    const missing = evalBudget(scene({ probes: { variance: 500 } })).budget;
    expect(checkOf(missing, 'probes.nonBgRatio').verdict).toBe('fail');
    expect(checkOf(missing, 'probes.nonBgRatio').value).toBeNull();
    const midWay = evalBudget(scene({ probes: { nonBgRatio: 0.5, variance: 500, points: [{ nonBgRatio: 0.01, variance: 400 }] } })).budget;
    expect(checkOf(midWay, 'probes.nonBgRatio').verdict).toBe('fail');
  });

  it('硬失败：GPU 计时回退（gpu=null）、有效样本不足', () => {
    const fb = evalBudget(scene({ timingSource: 'raf-fallback', gpuFallbackReason: 'gpu>frame*1.5+0.5' })).budget;
    expect(checkOf(fb, 'gpu.timing').verdict).toBe('fail');
    expect(checkOf(fb, 'gpu.timing').reason).toBe('gpu>frame*1.5+0.5');
    expect(fb.verdict).toBe('fail');
    const few = evalBudget(scene({ gpuMs: seq(5, 30) })).budget;
    expect(checkOf(few, 'samples.gpu').verdict).toBe('fail');
    expect(checkOf(few, 'samples.cpu').verdict).toBe('pass');
    expect(few.verdict).toBe('fail');
  });

  it('硬失败：pageErrors / cdpErrors / 场景 ok=false', () => {
    const pe = evalBudget(scene({ probes: { nonBgRatio: 0.5, variance: 500, pageErrors: ['TypeError: boom'] } })).budget;
    expect(checkOf(pe, 'probes.pageErrors').verdict).toBe('fail');
    const ce = evalBudget(scene({ probes: { nonBgRatio: 0.5, variance: 500, cdpErrors: ['Uncaught x'] } })).budget;
    expect(checkOf(ce, 'probes.cdpErrors').verdict).toBe('fail');
    const bad = scene();
    bad.ok = false;
    bad.error = 'timeout';
    expect(checkOf(evalBudget(bad).budget, 'scene.ok').verdict).toBe('fail');
    expect(evalBudget(bad).budget.verdict).toBe('fail');
  });

  it('cleanup 未上报 → 不判失败但记 cleanup-missing 警告', () => {
    const s = scene();
    s.cleanup = null;
    const { budget, warnings } = evalBudget(s);
    expect(budget.checks.some((c) => c.metric === 'cleanup')).toBe(false);
    expect(budget.verdict).toBe('pass');
    expect(warnings).toContain('cleanup-missing:demo');
  });

  it('skipped 场景：collect 模式 verdict=skipped 不算失败；--check 模式 skip=fail（scene.skipped 硬失败）', () => {
    const s = scene();
    s.skipped = true;
    s.skipReason = 'fixture-missing';
    const collect = evalBudget(s, { check: false });
    expect(collect.budget.verdict).toBe('skipped');
    expect(collect.budget.checks).toEqual([]);
    expect(collect.budget.applied).toBe(false);
    const sumCollect = summarizeCheck([{ ...s, budget: collect.budget }]);
    expect(sumCollect.ok).toBe(true);
    expect(sumCollect.skipped).toBe(1);

    const checked = evalBudget(s, { check: true });
    expect(checked.budget.verdict).toBe('fail');
    expect(checked.budget.checks).toHaveLength(1);
    expect(checked.budget.checks[0].metric).toBe('scene.skipped');
    expect(checked.budget.checks[0].verdict).toBe('fail');
    expect(checked.warnings.some((w) => w.startsWith('skipped-fails-check:demo:fixture-missing'))).toBe(true);
    const sumChecked = summarizeCheck([{ ...s, budget: checked.budget }]);
    expect(sumChecked.ok).toBe(false);
    expect(sumChecked.budgetFailures).toBe(1);
    expect(sumChecked.skipped).toBe(1);
  });
});

describe('minValidSamples 按指标覆写（第三波 F3：{ gpu?, cpu?, frame? }，缺省沿用统一值）', () => {
  const sampleCounts = (gpu: number, cpu = N, frame = N) => scene({ gpuMs: seq(5, gpu), cpuMs: seq(1, cpu), frameMs: seq(16.5, frame) });

  it('场景段对象 { gpu: 50 }：仅放宽 gpu 门槛，cpu/frame 仍沿用统一值 60', () => {
    const budgets = { ...BUDGETS, scenes: { demo: { ...BUDGETS.scenes.demo, minValidSamples: { gpu: 50 } } } };
    const pass = evalBudget(sampleCounts(50, 60, 60), { budgets }).budget;
    expect(checkOf(pass, 'samples.gpu')).toMatchObject({ verdict: 'pass', limitMin: 50, value: 50 });
    expect(checkOf(pass, 'samples.cpu')).toMatchObject({ verdict: 'pass', limitMin: 60 });
    expect(checkOf(pass, 'samples.frame')).toMatchObject({ verdict: 'pass', limitMin: 60 });
    expect(pass.verdict).toBe('pass');
    // 红：gpu 49 < 50；cpu 59 < 60 仍按统一值拦
    const gpuFail = evalBudget(sampleCounts(49, 60, 60), { budgets }).budget;
    expect(checkOf(gpuFail, 'samples.gpu')).toMatchObject({ verdict: 'fail', limitMin: 50 });
    expect(gpuFail.verdict).toBe('fail');
    const cpuFail = evalBudget(sampleCounts(60, 59, 60), { budgets }).budget;
    expect(checkOf(cpuFail, 'samples.cpu')).toMatchObject({ verdict: 'fail', limitMin: 60 });
    expect(cpuFail.verdict).toBe('fail');
  });

  it('场景段数值仍统一覆盖三指标（旧行为兼容）', () => {
    const budgets = { ...BUDGETS, scenes: { demo: { ...BUDGETS.scenes.demo, minValidSamples: 20 } } };
    const b = evalBudget(sampleCounts(25, 25, 25), { budgets }).budget;
    expect(checkOf(b, 'samples.gpu')?.limitMin).toBe(20);
    expect(checkOf(b, 'samples.cpu')?.limitMin).toBe(20);
    expect(checkOf(b, 'samples.frame')?.limitMin).toBe(20);
    expect(b.verdict).toBe('pass');
    const low = evalBudget(sampleCounts(19, 25, 25), { budgets }).budget;
    expect(checkOf(low, 'samples.gpu')).toMatchObject({ verdict: 'fail', limitMin: 20 });
  });

  it('defaults 对象与场景对象逐层合并：场景覆盖对应指标，其余沿用 defaults / 硬缺省 60', () => {
    const budgets = {
      ...BUDGETS,
      defaults: { ...BUDGETS.defaults, minValidSamples: { gpu: 40, frame: 30 } },
      scenes: { demo: { ...BUDGETS.scenes.demo, minValidSamples: { gpu: 50 } } },
    };
    const b = evalBudget(sampleCounts(50, 60, 30), { budgets }).budget;
    expect(checkOf(b, 'samples.gpu')?.limitMin).toBe(50);
    expect(checkOf(b, 'samples.cpu')?.limitMin).toBe(60);
    expect(checkOf(b, 'samples.frame')?.limitMin).toBe(30);
    expect(b.verdict).toBe('pass');
  });

  it('resolveMinValidSamples：数值 / 对象 / 缺省 / 非法值回落', () => {
    expect(resolveMinValidSamples({}, {})).toEqual({ gpu: 60, cpu: 60, frame: 60 });
    expect(resolveMinValidSamples({ minValidSamples: 20 }, { minValidSamples: 30 })).toEqual({ gpu: 20, cpu: 20, frame: 20 });
    expect(resolveMinValidSamples({ minValidSamples: { gpu: 50 } }, { minValidSamples: 30 })).toEqual({ gpu: 50, cpu: 30, frame: 30 });
    expect(resolveMinValidSamples({ minValidSamples: { gpu: 'x', cpu: Number.NaN } }, { minValidSamples: { gpu: 40 } }))
      .toEqual({ gpu: 40, cpu: 60, frame: 60 });
    expect(resolveMinValidSamples({ minValidSamples: {} }, { minValidSamples: 25 })).toEqual({ gpu: 25, cpu: 25, frame: 25 });
  });
});

describe('summarizeCheck', () => {
  it('统计 sceneFailures / budgetFailures / skipped，合并 warnings 去重', () => {
    const good = scene();
    good.budget = evalBudget(good).budget;
    const bad = scene({ cpuMs: seq(2) });
    bad.budget = evalBudget(bad).budget;
    const warnScene = scene();
    warnScene.budget = evalBudget(warnScene, { fp: OTHER_FP }).budget;
    const skipped = scene();
    skipped.skipped = true;
    skipped.budget = evalBudget(skipped, { check: false }).budget;
    const sum = summarizeCheck([good, bad, warnScene, skipped], ['skipped:demo:x', 'skipped:demo:x']);
    expect(sum.sceneFailures).toBe(0);
    expect(sum.budgetFailures).toBe(1);
    expect(sum.skipped).toBe(1);
    expect(sum.ok).toBe(false);
    expect(sum.warnings.filter((w) => w === 'skipped:demo:x')).toHaveLength(1);
    expect(sum.warnings.some((w) => w.startsWith('baseline-missing'))).toBe(true);
    const failed = scene();
    failed.ok = false;
    failed.error = 'x';
    failed.budget = evalBudget(failed).budget;
    const sum2 = summarizeCheck([good, failed]);
    expect(sum2.sceneFailures).toBe(1);
    expect(sum2.ok).toBe(false);
  });
});

describe('仓库真实 budgets.json / baselines.json 标定守卫（第三波审查修复）', () => {
  const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
  const budgets = JSON.parse(fs.readFileSync(resolve(REPO, 'scripts/bench/budgets.json'), 'utf8'));
  const baselines = JSON.parse(fs.readFileSync(resolve(REPO, 'scripts/bench/baselines.json'), 'utf8'));
  const fp = budgets.calibrated.fingerprint;
  const rows = baselines[fp];

  it('cpu.medianMs 回归护栏 minAbsMs ≤ 0.15：放行单步量化抖动（0.1↔0.2），两个步长（0.1→0.3）必判回归', () => {
    for (const [key, scene] of Object.entries(budgets.scenes)) {
      const guard = scene.regression['cpu.medianMs'];
      if (key === 'terrain-imagery') {
        // 基线 1.5 ms、跨轮 1.3–1.9：护栏 40% / 0.5（回退到优化前 2.5 ms 仍判回归）
        expect(guard).toEqual({ pct: 40, minAbsMs: 0.5 });
        continue;
      }
      expect(guard.minAbsMs, `${key} cpu.medianMs minAbsMs`).toBeLessThanOrEqual(0.15);
    }
    // 行为：基线 0.1 ms 下 0.2 通过、0.3 判回归（用仓库真实护栏）
    const real = budgets.scenes['city-tiles'];
    const cpuScene = (v) => scene({ cpuMs: seq(v) });
    const pass = evalBudget(cpuScene(0.2), { budgets: { ...BUDGETS, scenes: { demo: real } }, baselines: { [FP]: { demo: { ...BASELINE, 'cpu.medianMs': 0.1 } } } }).budget;
    expect(checkOf(pass, 'cpu.medianMs')?.verdict).toBe('pass');
    const fail = evalBudget(cpuScene(0.3), { budgets: { ...BUDGETS, scenes: { demo: real } }, baselines: { [FP]: { demo: { ...BASELINE, 'cpu.medianMs': 0.1 } } } }).budget;
    expect(checkOf(fail, 'cpu.medianMs')?.verdict).toBe('fail');
  });

  it('每个基线场景都有独立 budgets 条目（变体不回退到基场景上限）', () => {
    // 基线 `splats-1m:full` 由基键 `splats-1m` 承载；其余行必须一一对应
    for (const key of Object.keys(rows)) {
      const budgetKey = key === 'splats-1m:full' ? 'splats-1m' : key;
      expect(budgets.scenes[budgetKey], `budgets 缺条目：${budgetKey}`).toBeDefined();
    }
    // 新变体各自的 limits 按公式来自自己的基线，而不是 fullOrbit 的复制
    for (const key of ['splats-1m:lod', 'splats-1m:budget200k', 'splats-1m:lodOrbit', 'splats-1m:budget200kOrbit']) {
      const m = rows[key];
      const lim = budgets.scenes[key].limits;
      expect(lim['gpu.medianMs'].max).toBe(Math.ceil(m['gpu.medianMs'] * 3 * 100 - 1e-9) / 100);
      expect(lim['gpu.p95Ms'].max).toBe(Math.ceil(m['gpu.p95Ms'] * 3 * 100 - 1e-9) / 100);
      expect(lim['cpu.medianMs'].max).toBe(Math.ceil(m['cpu.medianMs'] * 5 * 100 - 1e-9) / 100);
      expect(lim['load.ms'].max).toBe(Math.ceil(m['load.ms'] * 2.5 * 100 - 1e-9) / 100);
    }
  });
});
