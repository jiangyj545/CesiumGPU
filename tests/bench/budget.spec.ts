import { describe, expect, it } from 'vitest';
import { aggregateRepeats, evaluateSceneBudget, summarizeCheck } from '../../scripts/bench/lib/schema.mjs';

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
