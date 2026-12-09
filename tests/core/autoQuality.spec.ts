import { describe, expect, it } from 'vitest';
import {
  AUTO_QUALITY_CONSTANTS,
  AutoQualityController,
  autoQualityFromUrl,
  buildQualityLadder,
  computeBudgetMs,
  effectiveDpr,
  medianAtLeast3,
  validateSseScale,
  type AutoQualityDecision,
} from '../../src/core/AutoQuality';

/**
 * autoQuality.spec.ts — 自动画质纯逻辑（设计文档 6.1 的 A / B 组；纯 node，不碰 GPU / DOM）。
 *
 * 大白话：造一个「假引擎」——每帧告诉控制器「这帧 GPU 花了多少毫秒」，看控制器什么时候决定
 * 升降档。期望值全部按设计文档 4.1 的算法手算（60 Hz、预算 13.3 ms、时间容差 ±300 ms）。
 */

const DISPLAY = 16.667;                       // 与 DISPLAY_DEFAULT_MS 相同
const BUDGET = computeBudgetMs(DISPLAY, false); // 13.3
const C = AUTO_QUALITY_CONSTANTS;

/** 4.1 算例的成本模型（按档）：rung 0 = 40 ms … rung 12 = 4 ms。 */
const COST = [40, 30, 22, 16, 12, 9, 7, 7, 7, 6, 5, 4.5, 4];
const costOfRung = (rung: number): number => COST[rung] as number;

/** 让某档的比值落到指定值（GPU 模式）：cost = ratio × 预算。 */
const costForRatio = (ratio: number): number => ratio * BUDGET;

interface SimOptions {
  mode: 'gpu' | 'frame';
  /** 当前档、当前时刻的 GPU 成本（ms）。 */
  costAt: (rung: number, t: number) => number;
  seconds: number;
  startRung?: number;
  /** 出帧间隔（ms）；缺省 = 显示帧。帧模式忽略（按 vsync 量化出的帧间隔走）。 */
  dtMs?: number;
  /** GPU 模式下推给控制器的帧间隔；缺省 max(显示帧, 成本)。 */
  frameMs?: number | ((cost: number) => number);
  /** 主线程忙碌时长（ms）；缺省 2。 */
  cpuMs?: number;
  /** 提交→完成延迟（ms）；缺省不推队列样本。 */
  queueMs?: number;
  /** 时刻 t 是否出帧；缺省恒 true。 */
  framesOn?: (t: number) => boolean;
  /** 每帧 evaluate 之前的钩子（注入时间线断裂等）。 */
  beforeEach?: (c: AutoQualityController, t: number) => void;
}

interface SimResult { controller: AutoQualityController; decisions: AutoQualityDecision[] }

/**
 * 模拟夹具：start(0, startRung) 后按帧步进 nowMs——出帧时推帧样本（GPU 模式再推 GPU 样本；
 * 帧模式 frameMs = max(显示帧, ceil(cost / 显示帧) × 显示帧) 模拟 vsync 量化）并 evaluate。
 * 只收集 evaluate 返回的决策（start 落到记忆档位的那条不算）。
 */
function simulate(o: SimOptions): SimResult {
  const c = new AutoQualityController();
  c.setBudget(BUDGET);
  c.start(0, o.startRung ?? 0);
  const decisions: AutoQualityDecision[] = [];
  const end = o.seconds * 1000;
  let t = 0;
  for (;;) {
    const cost = o.costAt(c.rung, t);
    const frameMs = o.mode === 'frame' ? Math.max(DISPLAY, Math.ceil(cost / DISPLAY) * DISPLAY) : (o.dtMs ?? DISPLAY);
    t += frameMs;
    if (t > end + 1e-6) break;
    o.beforeEach?.(c, t);
    if (o.framesOn && !o.framesOn(t)) {
      c.pushFrame({ nowMs: t, frameMs: null, cpuMs: Number.NaN });
    } else {
      const fm = typeof o.frameMs === 'function' ? o.frameMs(cost) : (o.frameMs ?? Math.max(DISPLAY, cost));
      c.pushFrame({ nowMs: t, frameMs: o.mode === 'frame' ? frameMs : fm, cpuMs: o.cpuMs ?? 2 });
      if (o.mode === 'gpu') c.pushGpu({ frameNowMs: t, gpuMs: cost });
      if (o.queueMs !== undefined) c.pushQueue({ nowMs: t, queueMs: o.queueMs });
    }
    const d = c.evaluate(t);
    if (d) decisions.push(d);
  }
  return { controller: c, decisions };
}

/** 决策简写 `reason from->to`。 */
const tag = (d: AutoQualityDecision): string => `${d.reason} ${d.from}->${d.to}`;
/** 决策时刻是否落在 [lo, hi]（ms）。 */
const at = (d: AutoQualityDecision, lo: number, hi: number): boolean => d.atMs >= lo && d.atMs <= hi;

// ── A 组：纯函数 ─────────────────────────────────────────────────────────────

describe('A 组：纯函数', () => {
  it('A1 computeBudgetMs：max(下限, 0.8 × 显示帧 保留一位小数)', () => {
    expect(computeBudgetMs(16.667, false)).toBe(13.3);
    expect(computeBudgetMs(16.667, true)).toBe(14);
    expect(computeBudgetMs(6.944, false)).toBe(5.6);
    expect(computeBudgetMs(4, false)).toBe(5.5);
    expect(computeBudgetMs(8.333, true)).toBe(14);
    expect(computeBudgetMs(33.3, false)).toBe(26.6);
  });

  it('A2 effectiveDpr：min(dpr, cap) × renderScale（系数为 1 时乘法精确）', () => {
    expect(effectiveDpr(2, 1.5, 1)).toBe(1.5);
    expect(effectiveDpr(2, 1.5, 0.7)).toBeCloseTo(1.05, 12);
    expect(effectiveDpr(1, Number.POSITIVE_INFINITY, 1)).toBe(1);
    expect(effectiveDpr(2, Number.POSITIVE_INFINITY, 0.85)).toBeCloseTo(1.7, 12);
    // 缺省路径逐位不变：任何 dpr / cap 下乘 1 都等于原公式
    expect(effectiveDpr(1.25, 1.5, 1)).toBe(Math.min(1.25, 1.5));
  });

  it('A3 buildQualityLadder：缺省 13 档且与 4.1 的表逐项相等；第 0 档恒 {1,1,1}；单调', () => {
    const ladder = buildQualityLadder({ maxSseScale: 4, minRenderScale: 0.5, shadowEnabled: true, baseShadowSize: 2048 });
    expect(ladder).toHaveLength(13);
    const table: [number, number, number][] = [
      [1, 1, 1], [1.3, 1, 1], [1.69, 1, 1], [2.197, 1, 1], [2.856, 1, 1], [3.713, 1, 1], [4, 1, 1],
      [4, 0.5, 1], [4, 0.25, 1], [4, 0.25, 0.85], [4, 0.25, 0.7], [4, 0.25, 0.6], [4, 0.25, 0.5],
    ];
    ladder.forEach((r, i) => {
      expect(r.sseScale).toBeCloseTo(table[i]![0], 3);
      expect(r.shadowScale).toBe(table[i]![1]);
      expect(r.renderScale).toBe(table[i]![2]);
    });
    expect(ladder[0]).toEqual({ sseScale: 1, shadowScale: 1, renderScale: 1 });
    // SSE 段严格按 SSE_STEP^k 生成（未舍入）
    expect(ladder[1]!.sseScale).toBeCloseTo(1.3, 12);
    expect(ladder[3]!.sseScale).toBeCloseTo(1.3 ** 3, 12);
    for (let i = 1; i < ladder.length; i++) {
      expect(ladder[i]!.sseScale).toBeGreaterThanOrEqual(ladder[i - 1]!.sseScale);
      expect(ladder[i]!.shadowScale).toBeLessThanOrEqual(ladder[i - 1]!.shadowScale);
      expect(ladder[i]!.renderScale).toBeLessThanOrEqual(ladder[i - 1]!.renderScale);
    }
  });

  it('A3 buildQualityLadder：阴影关 / 基准边长 / maxSseScale / minRenderScale 的分段规则', () => {
    const noShadow = buildQualityLadder({ maxSseScale: 4, minRenderScale: 0.5, shadowEnabled: false, baseShadowSize: 2048 });
    expect(noShadow).toHaveLength(11);                 // 没有 7、8 两档
    expect(noShadow[7]).toEqual({ sseScale: 4, shadowScale: 1, renderScale: 0.85 });

    const base1024 = buildQualityLadder({ maxSseScale: 4, minRenderScale: 0.5, shadowEnabled: true, baseShadowSize: 1024 });
    expect(base1024).toHaveLength(12);                 // 阴影段只有 512 一档
    expect(base1024.filter((r) => r.shadowScale < 1 && r.renderScale === 1)).toEqual([
      { sseScale: 4, shadowScale: 0.5, renderScale: 1 },
    ]);

    const base512 = buildQualityLadder({ maxSseScale: 4, minRenderScale: 0.5, shadowEnabled: true, baseShadowSize: 512 });
    expect(base512).toHaveLength(11);                  // 阴影段 0 档
    expect(base512.every((r) => r.shadowScale === 1)).toBe(true);

    // maxSseScale = 2：SSE 段 = 1.3、1.69（都 < 2）再补 2.0（规则 1；文档 A3 例子漏了 1.69）
    const sse2 = buildQualityLadder({ maxSseScale: 2, minRenderScale: 0.5, shadowEnabled: false, baseShadowSize: 2048 });
    expect(sse2.map((r) => Number(r.sseScale.toFixed(6)))).toEqual([1, 1.3, 1.69, 2, 2, 2, 2, 2]);

    const min075 = buildQualityLadder({ maxSseScale: 4, minRenderScale: 0.75, shadowEnabled: false, baseShadowSize: 2048 });
    expect(min075.filter((r) => r.renderScale < 1).map((r) => r.renderScale)).toEqual([0.85]);

    const min09 = buildQualityLadder({ maxSseScale: 4, minRenderScale: 0.9, shadowEnabled: false, baseShadowSize: 2048 });
    expect(min09.filter((r) => r.renderScale < 1).map((r) => r.renderScale)).toEqual([0.9]); // 一个都没有 → 补 minRenderScale
  });

  it('A4 autoQualityFromUrl：无参数 / 开 / 关 / 预算 / 记忆', () => {
    expect(autoQualityFromUrl('')).toBeUndefined();
    expect(autoQualityFromUrl('?q=low')).toBeUndefined();
    expect(autoQualityFromUrl('?autoqBudget=7.5')).toBeUndefined(); // 没有 autoq 一律忽略
    expect(autoQualityFromUrl('?autoq=1')).toEqual({ enabled: true });
    expect(autoQualityFromUrl('?autoq=0')).toEqual({ enabled: false }); // 仍申请特性，专供零回归验收
    expect(autoQualityFromUrl('?autoq=1&autoqBudget=7.5')).toEqual({ enabled: true, budgetMs: 7.5 });
    expect(autoQualityFromUrl('?autoq=1&autoqBudget=abc')).toEqual({ enabled: true });
    expect(autoQualityFromUrl('?autoq=1&autoqBudget=-1')).toEqual({ enabled: true });
    expect(autoQualityFromUrl('?autoq=1&autoqRemember=1')).toEqual({ enabled: true, remember: true });
  });

  it('A5 medianAtLeast3：升序取 v[n >> 1]；不足 3 个 → NaN；不改入参', () => {
    expect(medianAtLeast3([3, 1, 2])).toBe(2);
    expect(medianAtLeast3([1, 2, 3, 4])).toBe(3);
    expect(medianAtLeast3([5, 1, 1, 9, 4])).toBe(4);
    expect(medianAtLeast3([])).toBeNaN();
    expect(medianAtLeast3([1])).toBeNaN();
    expect(medianAtLeast3([1, 2])).toBeNaN();
    const input = [3, 1, 2];
    medianAtLeast3(input);
    expect(input).toEqual([3, 1, 2]);
  });

  it('A6 validateSseScale：非有限或 ≤ 0 → RangeError；合法值原样返回', () => {
    for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => validateSseScale(bad)).toThrow(RangeError);
    }
    expect(validateSseScale(1.5)).toBe(1.5);
    expect(validateSseScale(1)).toBe(1);
  });
});

// ── B 组：控制器 ─────────────────────────────────────────────────────────────

describe('B 组：控制器（GPU 模式除非注明；预算 13.3）', () => {
  it('B1 收敛：down-hurry 0->2 → down 2->4，此后 60 s 无决策，终态 rung 4', () => {
    const { controller, decisions } = simulate({ mode: 'gpu', costAt: (r) => costOfRung(r), seconds: 65 });
    expect(decisions).toHaveLength(2);
    expect(tag(decisions[0]!)).toBe('down-hurry 0->2'); // 首次评估 ratio 3.0 → 跨 2 档
    expect(at(decisions[0]!, 2000, 2300)).toBe(true);
    expect(tag(decisions[1]!)).toBe('down 2->4');       // ratio 1.65 → 跨 2 档，满 1500 驻留
    expect(at(decisions[1]!, 3500, 3800)).toBe(true);
    expect(controller.rung).toBe(4);                    // rung 4 的 ratio 0.90 落入死区
    expect(controller.saturated).toBe(false);
    expect(decisions[0]!.rung.sseScale).toBeCloseTo(1.69, 12);
    expect(decisions[1]!.rung.sseScale).toBeCloseTo(2.8561, 9);
  });

  it('B2 恢复：rung 4 稳定后成本全改 4 ms → up 4->2、up 2->0，到 0 停', () => {
    const { controller, decisions } = simulate({
      mode: 'gpu', seconds: 12, costAt: (r, t) => (t < 6000 ? costOfRung(r) : 4),
    });
    expect(decisions.map(tag)).toEqual(['down-hurry 0->2', 'down 2->4', 'up 4->2', 'up 2->0']);
    expect(at(decisions[2]!, 6000, 7000)).toBe(true);                     // 距上次调档早已满 1500
    expect(decisions[3]!.atMs - decisions[2]!.atMs).toBeGreaterThanOrEqual(C.DWELL_MS - 1e-6);
    expect(controller.rung).toBe(0);
  });

  it('B3 死区：ratio 1.075 与 0.80 各跑 30 s → 0 条决策', () => {
    for (const ratio of [1.075, 0.8]) {
      const { controller, decisions } = simulate({ mode: 'gpu', seconds: 30, costAt: () => costForRatio(ratio) });
      expect(decisions).toHaveLength(0);
      expect(controller.rung).toBe(0);
    }
  });

  it('B4 上调需连续两次富余：rung 1 起、ratio 0.60 → 2000 / 2500 / … 3000 之前不动，t ≥ 3000 才 up 1->0', () => {
    const { controller, decisions } = simulate({ mode: 'gpu', seconds: 6, startRung: 1, costAt: () => costForRatio(0.6) });
    expect(decisions).toHaveLength(1);
    expect(tag(decisions[0]!)).toBe('up 1->0'); // UP_DWELL_MS 3000 与两次确认都满足
    expect(at(decisions[0]!, 3000, 3300)).toBe(true);
    expect(controller.rung).toBe(0);
  });

  it('B5 最小驻留：ratio 5 → 相邻决策间隔 ≥ 500；ratio 1.3 → ≥ 1500；一次 evaluate 至多一条', () => {
    const hurry = simulate({ mode: 'gpu', seconds: 6, costAt: () => costForRatio(5) });
    expect(hurry.decisions.length).toBeGreaterThanOrEqual(4);
    expect(hurry.decisions.every((d) => d.reason === 'down-hurry')).toBe(true);
    for (let i = 1; i < hurry.decisions.length; i++) {
      expect(hurry.decisions[i]!.atMs - hurry.decisions[i - 1]!.atMs).toBeGreaterThanOrEqual(C.HURRY_MS - 1e-6);
    }
    const normal = simulate({ mode: 'gpu', seconds: 20, costAt: () => costForRatio(1.3) });
    expect(normal.decisions.length).toBeGreaterThanOrEqual(3);
    expect(normal.decisions[0]!.reason).toBe('down');
    for (let i = 1; i < normal.decisions.length; i++) {
      expect(normal.decisions[i]!.atMs - normal.decisions[i - 1]!.atMs).toBeGreaterThanOrEqual(C.DWELL_MS - 1e-6);
    }
  });

  it('B6 跨档步长：ratio 1.65 → +2；ratio 1.3 → +1；末档钳住不越界', () => {
    const far = simulate({ mode: 'gpu', seconds: 3, costAt: () => costForRatio(1.65) });
    expect(tag(far.decisions[0]!)).toBe('down 0->2');
    const near = simulate({ mode: 'gpu', seconds: 3, costAt: () => costForRatio(1.3) });
    expect(tag(near.decisions[0]!)).toBe('down 0->1');
    const clamped = simulate({ mode: 'gpu', seconds: 3, startRung: 11, costAt: () => costForRatio(1.65) });
    expect(tag(clamped.decisions[0]!)).toBe('down 11->12');
    expect(clamped.controller.rung).toBe(12);
    expect(clamped.controller.rungCount).toBe(13);
  });

  it('B7 上限：成本恒 500 ms → 急降到 rung 12 后 saturated，此后 evaluate 恒 null、不抛错', () => {
    const { controller, decisions } = simulate({ mode: 'gpu', seconds: 8, frameMs: 500, costAt: () => 500 });
    expect(decisions.map(tag)).toEqual([
      'down-hurry 0->2', 'down-hurry 2->4', 'down-hurry 4->6', 'down-hurry 6->8', 'down-hurry 8->10', 'down-hurry 10->12',
    ]);
    expect(controller.rung).toBe(12);
    expect(controller.saturated).toBe(true);
    expect(controller.evaluate(20_000)).toBeNull();
    expect(controller.evaluate(20_500)).toBeNull();
  });

  it('B8 下限：成本恒 0.5 ms → 从 0 不动；从 rung 12 一路 up 到 0 后停', () => {
    const bottom = simulate({ mode: 'gpu', seconds: 5, costAt: () => 0.5 });
    expect(bottom.decisions).toHaveLength(0);
    expect(bottom.controller.rung).toBe(0);
    const climb = simulate({ mode: 'gpu', seconds: 12, startRung: 12, costAt: () => 0.5 });
    expect(climb.decisions.map(tag)).toEqual(['up 12->10', 'up 10->8', 'up 8->6', 'up 6->4', 'up 4->2', 'up 2->0']);
    expect(climb.controller.rung).toBe(0);
    // 到 0 之后再跑也不再有决策（上面 12 s 里最后一条之后已无样本驱动）
    expect(climb.decisions[climb.decisions.length - 1]!.atMs).toBeLessThan(11_000);
  });

  it('B9 弹回抑制：down → up → 1.5 s 内再 down = 弹回，此后 30 s 被 hold、再被 ceiling 挡到 66.5 s', () => {
    // 成本模型：rung 1 超预算（15）、降一档到 rung 2 富余（9.5，ratio 0.71），其余 15
    const { controller, decisions } = simulate({
      mode: 'gpu', seconds: 67, startRung: 1, costAt: (r) => (r === 2 ? 9.5 : 15),
    });
    expect(decisions.length).toBe(4);
    expect(tag(decisions[0]!)).toBe('down 1->2');
    expect(at(decisions[0]!, 2000, 2300)).toBe(true);
    expect(tag(decisions[1]!)).toBe('up 2->1');           // 富余 0.71、满 3 s 驻留与两次确认
    expect(at(decisions[1]!, 5000, 5300)).toBe(true);
    expect(tag(decisions[2]!)).toBe('down 1->2');         // 距上调 1500 ms < 10 s → 判弹回
    expect(at(decisions[2]!, 6500, 6800)).toBe(true);
    // 此后到 t = 66000 无任何决策（前 30 s 被 hold 挡住，之后被 ceiling 挡住）
    expect(decisions.filter((d) => d.atMs > 6800 && d.atMs <= 66_000)).toHaveLength(0);
    expect(tag(decisions[3]!)).toBe('up 2->1');           // t ≥ 66500 才允许再次上调
    expect(decisions[3]!.atMs).toBeGreaterThanOrEqual(C.CEILING_MS + decisions[2]!.atMs);
    expect(controller.rung).toBe(1);
  });

  it('B10 帧间隔模式（D7）：16.67 ms 零决策；超载 → down-hurry；恢复后 ≥ 30 s 才 probe-up；再掉下去 → down 且 30 s 内不再 probe-up', () => {
    const idle = simulate({ mode: 'frame', seconds: 60, costAt: () => 5 });
    expect(idle.decisions).toHaveLength(0);
    expect(idle.controller.metrics.timed).toBe(false);
    expect(idle.controller.metrics.source).toBe('frame');

    // 0–3 s 重负载（帧被 vsync 量化成 3 个显示帧）；之后转轻；probe-up 之后若仍在 rung ≤ 3 再转重
    const { controller, decisions } = simulate({
      mode: 'frame', seconds: 59,
      costAt: (r, t) => (t < 3000 || (t >= 31_000 && r <= 3) ? 40 : 5),
    });
    const early = decisions.filter((d) => d.atMs < 30_000 - 300);
    expect(early.length).toBeGreaterThanOrEqual(2);
    expect(early.every((d) => d.reason === 'down-hurry')).toBe(true);
    const probes = decisions.filter((d) => d.reason === 'probe-up');
    expect(probes).toHaveLength(1);
    expect(probes[0]!.atMs).toBeGreaterThanOrEqual(30_000 - 300); // 至少 30 s 后才出现一次 probe-up
    expect(probes[0]!.atMs).toBeLessThanOrEqual(30_000 + C.UP_DWELL_MS);
    const after = decisions.filter((d) => d.atMs > probes[0]!.atMs);
    expect(after.length).toBeGreaterThanOrEqual(1);
    expect(after[0]!.reason).toBe('down-hurry');          // 帧又掉下去 → 降档
    expect(after[0]!.from).toBe(probes[0]!.to);
    expect(after[0]!.to).toBeGreaterThan(after[0]!.from);
    expect(controller.rung).toBeGreaterThanOrEqual(4);     // 30 s 内不再 probe-up（停在被降回去的档或更低）
    expect(after.filter((d) => d.reason === 'probe-up')).toHaveLength(0);
  });

  it('B11 behind：GPU 6 / 帧 40 / CPU 2 → behindMs ≈ 13.3 × 40 / 16.667、source behind、upBlocked、降档', () => {
    // 指标在首次调档前读（调档后 500 ms 内样本作废，窗口里帧数不足 20 就不判 behind）
    const probe = simulate({ mode: 'gpu', seconds: 2, dtMs: 40, frameMs: 40, cpuMs: 2, costAt: () => 6 });
    const m = probe.controller.metrics;
    expect(m.gpuMs).toBe(6);
    expect(m.frameMs).toBe(40);
    expect(m.behindMs).toBeCloseTo((13.3 * 40) / 16.667, 9);
    expect(m.source).toBe('behind');
    expect(m.upBlocked).toBe(true);
    expect(m.costMs).toBeCloseTo((13.3 * 40) / 16.667, 9);
    expect(m.displayMs).toBeCloseTo(16.667, 9);          // 慢帧不会被读成慢屏幕
    expect(probe.decisions).toHaveLength(0);              // 还在预热期
    const acting = simulate({ mode: 'gpu', seconds: 5, dtMs: 40, frameMs: 40, cpuMs: 2, costAt: () => 6 });
    expect(acting.decisions.length).toBeGreaterThan(0);
    expect(acting.decisions[0]!.reason).toBe('down-hurry'); // ratio 2.4
  });

  it('B12 队列阻塞恢复：GPU 5（ratio 0.38）且 queueMs 30（1.8 个显示帧，真积压）→ 不上调；无队列样本时才上调', () => {
    // 阈值 = 显示帧 × 1.5 ≈ 25 ms：原用例的 20 ms（1.2 帧）属于稳态延迟、不再算积压（见文末 Q 组）
    const blocked = simulate({ mode: 'gpu', seconds: 30, startRung: 2, queueMs: 30, costAt: () => 5 });
    expect(blocked.decisions).toHaveLength(0);
    expect(blocked.controller.metrics.upBlocked).toBe(true);
    expect(blocked.controller.rung).toBe(2);
    const free = simulate({ mode: 'gpu', seconds: 6, startRung: 2, costAt: () => 5 });
    expect(free.decisions.map(tag)).toEqual(['up 2->0']); // 远富余 → 跨 2 档
  });

  it('B13 试步：模型 A（省 2.7%）→ +2000 ms trial-revert 且封顶 8；模型 B（省 20%）→ 留在 9', () => {
    const run = (after: number) => simulate({ mode: 'gpu', seconds: 10, startRung: 8, costAt: (r) => (r <= 8 ? 15 : after) });
    const a = run(14.6);
    expect(a.decisions.map(tag)).toEqual(['down 8->9', 'trial-revert 9->8']);
    expect(a.decisions[1]!.atMs - a.decisions[0]!.atMs).toBeGreaterThanOrEqual(C.TRIAL_SETTLE_MS - 1e-6);
    expect(a.decisions[1]!.atMs - a.decisions[0]!.atMs).toBeLessThanOrEqual(C.TRIAL_SETTLE_MS + 300);
    expect(a.controller.futileResolution).toBe(true);
    expect(a.controller.trial).toBeNull();
    expect(a.controller.rung).toBe(8);
    expect(a.controller.saturated).toBe(true);             // 之后降档被封顶在 8
    const b = run(12.0);
    expect(b.decisions.map(tag)).toEqual(['down 8->9']);
    expect(b.controller.trial).toBeNull();
    expect(b.controller.futileResolution).toBe(false);
    expect(b.controller.rung).toBe(9);
    expect(b.controller.saturated).toBe(false);
    // 试步门槛：0.85 档少掉 27.75% 像素，门槛 = 27.75% / 5 = 5.55%
    expect(1 - 0.85 ** 2).toBeCloseTo(0.2775, 12);
  });

  it('B14 关闭恢复：rung 7 时 stop → { to: 0, reason: restore }、state {1,1,1}；再次 start 后 WARMUP_MS 内零决策', () => {
    const c = new AutoQualityController();
    c.setBudget(BUDGET);
    c.start(0, 7);
    expect(c.rung).toBe(7);
    const d = c.stop(1000);
    expect(d).toMatchObject({ from: 7, to: 0, reason: 'restore', atMs: 1000 });
    expect(c.state).toEqual({ sseScale: 1, shadowScale: 1, renderScale: 1 });
    expect(c.evaluate(1500)).toBeNull();                   // 已关闭
    c.start(2000);
    const ds: AutoQualityDecision[] = [];
    for (let t = 2016.667; t < 6000; t += 16.667) {
      // 帧间隔与 GPU 成本保持一致（GPU 不可能长期大于帧间隔，否则控制器会判「计时不可信」）
      c.pushFrame({ nowMs: t, frameMs: BUDGET * 10, cpuMs: 2 });
      c.pushGpu({ frameNowMs: t, gpuMs: BUDGET * 10 });    // 10 倍预算
      const d2 = c.evaluate(t);
      if (d2) ds.push(d2);
    }
    expect(ds.filter((x) => x.atMs < 4000)).toHaveLength(0);
    expect(ds.length).toBeGreaterThan(0);                  // 预热结束后恢复决策
    expect(c.rung).toBeGreaterThan(0);
    expect(c.log.some((line) => line.includes('restore 7->0'))).toBe(true);
  });

  it('B15 时间线断裂：两帧之间空 10 s 不会被当成慢帧；noteDiscontinuity 后 gpuMs / frameMs 为 NaN', () => {
    const c = new AutoQualityController();
    c.setBudget(BUDGET);
    c.start(0);
    const ds: AutoQualityDecision[] = [];
    let t = 0;
    const frame = (frameMs: number | null, gpuMs: number): void => {
      c.pushFrame({ nowMs: t, frameMs, cpuMs: 2 });
      c.pushGpu({ frameNowMs: t, gpuMs });
      const d = c.evaluate(t);
      if (d) ds.push(d);
    };
    for (; t < 1500 - 1e-6; ) { t += 16.667; frame(16.667, 20); } // 预热期内的超预算成本，尚无决策
    expect(ds).toHaveLength(0);
    t += 10_000;
    frame(10_000, 5);                     // 10 s 间隔超出 FRAME_MAX_MS → 记 null，不算慢帧
    expect(ds).toHaveLength(0);
    for (let i = 0; i < 150; i++) { t += 16.667; frame(16.667, 5); } // 之后 2.5 s 都是富余成本
    expect(ds).toHaveLength(0);
    expect(Number.isNaN(c.metrics.frameMs) || c.metrics.frameMs < 17).toBe(true);
    c.noteDiscontinuity(t);
    expect(c.metrics.gpuMs).toBeNaN();
    expect(c.metrics.frameMs).toBeNaN();
    expect(c.metrics.source).toBe('none');
    expect(c.evaluate(t + 16.667)).toBeNull();             // 样本窗已清 → 无从判断
  });

  it('B16 按需渲染样本：frameMs null 与有效帧交错 → 帧中位数只统计有效样本；只有 GPU 样本时评估照常', () => {
    const c = new AutoQualityController();
    c.setBudget(BUDGET);
    c.start(0);
    let t = 0;
    // ① 轻负载、隔帧出帧：null 不进中位数，帧中位数 = 有效样本
    for (let k = 1; k <= 400; k++) {
      t += 16.667;
      const rendered = k % 2 === 0;
      c.pushFrame({ nowMs: t, frameMs: rendered ? 16.667 : null, cpuMs: rendered ? 2 : Number.NaN });
      c.pushGpu({ frameNowMs: t, gpuMs: 5 });
      c.evaluate(t);
    }
    expect(c.metrics.frameMs).toBeCloseTo(16.667, 9);
    expect(c.metrics.cpuMs).toBe(2);
    // ② 重负载（帧间隔 40 ms）隔帧出帧：评估照常、判超载降档
    const heavy = new AutoQualityController();
    heavy.setBudget(BUDGET);
    heavy.start(0);
    const ds: AutoQualityDecision[] = [];
    for (let k = 1; k <= 400; k++) {
      t += 40;
      const rendered = k % 2 === 0;
      heavy.pushFrame({ nowMs: t, frameMs: rendered ? 40 : null, cpuMs: rendered ? 2 : Number.NaN });
      heavy.pushGpu({ frameNowMs: t, gpuMs: 40 });
      const d = heavy.evaluate(t);
      if (d) ds.push(d);
    }
    expect(heavy.metrics.frameMs).toBe(40);
    expect(ds.length).toBeGreaterThan(0);
    expect(tag(ds[0]!)).toBe('down-hurry 0->2');
    // ③ 只有 GPU 样本（没有帧样本）时评估照常
    const gpuOnly = new AutoQualityController();
    gpuOnly.setBudget(BUDGET);
    gpuOnly.start(0);
    const ds2: AutoQualityDecision[] = [];
    for (let k = 1; k <= 200; k++) {
      const now = k * 16.667;
      gpuOnly.pushGpu({ frameNowMs: now, gpuMs: 40 });
      const d = gpuOnly.evaluate(now);
      if (d) ds2.push(d);
    }
    expect(tag(ds2[0]!)).toBe('down-hurry 0->2');
    expect(Number.isNaN(gpuOnly.metrics.frameMs)).toBe(true);
  });

  it('B17 计时不可信：GPU 30 而帧 16.67 → source frame，日志恰含一条不可信记录', () => {
    const { controller, decisions } = simulate({ mode: 'gpu', seconds: 5, frameMs: 16.67, costAt: () => 30 });
    expect(controller.metrics.gpuMs).toBe(30);
    expect(controller.metrics.timed).toBe(false);
    expect(controller.metrics.source).toBe('frame');
    expect(controller.log.filter((line) => line.includes('timing-distrust'))).toHaveLength(1);
    expect(decisions).toHaveLength(0);                      // 帧 16.67 / 显示帧 16.667 ≈ 1.0，不超载
  });

  it('B18 刷新率只降不升（D6）：帧 6.94 ms → displayMs ≈ 6.94、budgetMs 5.6；随后帧 33 ms → displayMs 不变', () => {
    const c = new AutoQualityController();
    c.start(0);
    let t = 0;
    const run = (dt: number, n: number): void => {
      for (let i = 0; i < n; i++) {
        t += dt;
        c.pushFrame({ nowMs: t, frameMs: dt, cpuMs: 2 });
        c.pushGpu({ frameNowMs: t, gpuMs: 3 });
        c.evaluate(t);
      }
    };
    expect(c.metrics.displayMs).toBe(C.DISPLAY_DEFAULT_MS);
    run(6.94, 150); // 前 500 ms 样本被丢弃，之后 ≥ 30 个有效帧 → 估计更新
    expect(c.metrics.displayMs).toBeCloseTo(6.94, 9);
    expect(c.metrics.budgetMs).toBe(5.6);
    run(33, 90);
    expect(c.metrics.displayMs).toBeCloseTo(6.94, 9);
    expect(c.metrics.budgetMs).toBe(5.6);
  });

  it('B19 低于 20 fps：GPU 8、帧 60 → costMs 60、down-hurry', () => {
    const probe = simulate({ mode: 'gpu', seconds: 2, dtMs: 60, frameMs: 60, cpuMs: 2, costAt: () => 8 });
    expect(probe.controller.metrics.gpuMs).toBe(8);
    expect(probe.controller.metrics.costMs).toBe(60);
    const acting = simulate({ mode: 'gpu', seconds: 4, dtMs: 60, frameMs: 60, cpuMs: 2, costAt: () => 8 });
    expect(acting.decisions.length).toBeGreaterThan(0);
    expect(acting.decisions[0]!.reason).toBe('down-hurry');
  });

  it('B20 校验：setBudget 非法值 → RangeError，auto 回到自动值；阶梯 / startRung 非法 → RangeError', () => {
    const c = new AutoQualityController();
    for (const bad of [0, Number.NaN, -1, Number.POSITIVE_INFINITY]) {
      expect(() => c.setBudget(bad)).toThrow(RangeError);
    }
    c.setBudget(7);
    c.start(0);
    for (let k = 1; k <= 30; k++) {
      c.pushGpu({ frameNowMs: k * 16.667, gpuMs: 5 });
      c.evaluate(k * 16.667);
    }
    expect(c.metrics.budgetMs).toBe(7);
    c.setBudget('auto');
    c.evaluate(800);                                       // 越过 EVAL_MS 节流，重算指标
    expect(c.metrics.budgetMs).toBe(13.3);
    const base = { minRenderScale: 0.5, shadowEnabled: true, baseShadowSize: 2048 };
    for (const bad of [1, 0, -1, 16.5, Number.NaN]) {
      expect(() => buildQualityLadder({ ...base, maxSseScale: bad })).toThrow(RangeError);
    }
    for (const bad of [0.2, 1, 1.5, Number.NaN]) {
      expect(() => buildQualityLadder({ ...base, maxSseScale: 4, minRenderScale: bad })).toThrow(RangeError);
    }
    // maxSseScale = 16：1.3^1 … 1.3^10 都 < 16 → SSE 段 10 + 1 档，共 1 + 11 + 2 + 4 = 18 档
    expect(buildQualityLadder({ ...base, maxSseScale: 16 })).toHaveLength(18);
    expect(() => buildQualityLadder({ ...base, maxSseScale: 4, minRenderScale: 0.25 })).not.toThrow();
    expect(() => c.setLadder([], 0)).toThrow(RangeError);
    expect(() => c.start(0, -1)).toThrow(RangeError);
    expect(() => c.start(0, 1.5)).toThrow(RangeError);
  });

  it('B21 reset：rung 6 → 回 0、保持开启并重新预热（WARMUP_MS 内零决策，之后恢复）', () => {
    const c = new AutoQualityController();
    c.setBudget(BUDGET);
    c.start(0, 6);
    const ds: AutoQualityDecision[] = [];
    let t = 0;
    const frame = (gpuMs: number): void => {
      // 帧间隔与 GPU 成本保持一致（否则被判「计时不可信」）
      c.pushFrame({ nowMs: t, frameMs: Math.max(16.667, gpuMs), cpuMs: 2 });
      c.pushGpu({ frameNowMs: t, gpuMs });
      const d = c.evaluate(t);
      if (d) ds.push(d);
    };
    for (; t < 5000 - 1e-6; ) { t += 16.667; frame(10); }   // ratio 0.752 落在死区，停在 rung 6
    expect(ds).toHaveLength(0);
    expect(c.rung).toBe(6);
    const d = c.reset(t);
    expect(d).toMatchObject({ from: 6, to: 0, reason: 'reset', atMs: t });
    expect(c.rung).toBe(0);
    expect(c.state).toEqual({ sseScale: 1, shadowScale: 1, renderScale: 1 });
    const before = ds.length;
    for (let i = 0; i < 100; i++) { t += 16.667; frame(BUDGET * 10); } // ≈ 1.67 s，仍在预热
    expect(ds.length).toBe(before);
    for (let i = 0; i < 45; i++) { t += 16.667; frame(BUDGET * 10); }  // 过了预热（下一次调档还要再等 500 ms 驻留）
    expect(ds.length).toBe(before + 1);
    expect(ds[ds.length - 1]!.reason).toBe('down-hurry');
    expect(c.saturated).toBe(false);
  });
});

// ── M 组：localStorage 记忆的纯逻辑 + URL 预算参数 ─────────────────────────────
// 注意：import 声明写在文末同样合法（ESM 会把它提升到模块顶部）；按「只追加、不动文件头」的约定放这里。
import {
  parseQualityMemory,
  serializeQualityMemory,
  type AutoQualityMemory,
  type AutoQualityScreen,
} from '../../src/core/AutoQuality';

describe('M 组：记忆纯逻辑（parseQualityMemory / serializeQualityMemory）与 autoqBudget', () => {
  const SCREEN: AutoQualityScreen = { w: 1920, h: 1080, dpr: 1.5 };
  const entry = (rung: number): AutoQualityMemory => ({ rung, ...SCREEN });

  it('M1 serializeQualityMemory：字段顺序固定为 rung / w / h / dpr（「与已存不同」按文本比较，顺序不能漂）', () => {
    expect(serializeQualityMemory({ w: 1920, h: 1080, dpr: 1.5, rung: 3 })).toBe('{"rung":3,"w":1920,"h":1080,"dpr":1.5}');
    expect(serializeQualityMemory(entry(0))).toBe(serializeQualityMemory({ rung: 0, w: 1920, h: 1080, dpr: 1.5 }));
    expect(serializeQualityMemory(entry(3))).not.toBe(serializeQualityMemory(entry(4)));
  });

  it('M2 parseQualityMemory 合法：返回档位并钳到 [0, rungCount − 1]；0 不特殊', () => {
    expect(parseQualityMemory(serializeQualityMemory(entry(3)), SCREEN, 13)).toBe(3);
    expect(parseQualityMemory(serializeQualityMemory(entry(0)), SCREEN, 13)).toBe(0);
    expect(parseQualityMemory(serializeQualityMemory(entry(12)), SCREEN, 13)).toBe(12);
    expect(parseQualityMemory(serializeQualityMemory(entry(13)), SCREEN, 13)).toBe(12); // 越界 → 末档
    expect(parseQualityMemory(serializeQualityMemory(entry(99)), SCREEN, 13)).toBe(12);
    expect(parseQualityMemory(serializeQualityMemory(entry(7)), SCREEN, 5)).toBe(4);    // 阶梯配置变了（变短）
    expect(parseQualityMemory(serializeQualityMemory(entry(2)), SCREEN, 1)).toBe(0);
  });

  it('M3 往返一致：serialize → parse 得到同一档；同一输入两次序列化逐字节相同', () => {
    for (const rung of [0, 1, 2, 7, 9, 12]) {
      const raw = serializeQualityMemory(entry(rung));
      expect(parseQualityMemory(raw, SCREEN, 13)).toBe(rung);
      expect(serializeQualityMemory(entry(rung))).toBe(raw);
    }
  });

  it('M4 损坏 / 形状不对 → 0（等同没有记忆，不抛）；rungCount 不是正数 → 0', () => {
    const bad = [
      null, '', '   ', '{oops', 'null', '[]', '[3]', '42', '"3"', 'true',
      '{}', '{"w":1920,"h":1080,"dpr":1.5}',                       // 缺 rung
      '{"rung":"3","w":1920,"h":1080,"dpr":1.5}',                  // rung 是字符串
      '{"rung":1.5,"w":1920,"h":1080,"dpr":1.5}',                  // rung 不是整数
      '{"rung":-1,"w":1920,"h":1080,"dpr":1.5}',                   // rung 是负数
      '{"rung":3,"w":"1920","h":1080,"dpr":1.5}',                  // 指纹里是字符串 → 与数字不符
    ];
    for (const raw of bad) expect(parseQualityMemory(raw, SCREEN, 13), String(raw)).toBe(0);
    expect(parseQualityMemory(serializeQualityMemory(entry(3)), SCREEN, 0)).toBe(0);
    expect(parseQualityMemory(serializeQualityMemory(entry(3)), SCREEN, -1)).toBe(0);
  });

  it('M5 屏幕指纹不符 → 0：w / h / dpr 任一不同都不采用；三项全等（字段顺序、多余字段都不影响）→ 采用', () => {
    const raw = serializeQualityMemory(entry(6));
    expect(parseQualityMemory(raw, SCREEN, 13)).toBe(6);
    expect(parseQualityMemory(raw, { w: 1920, h: 1080, dpr: 1.25 }, 13)).toBe(0); // dpr 变了
    expect(parseQualityMemory(raw, { w: 1919, h: 1080, dpr: 1.5 }, 13)).toBe(0);
    expect(parseQualityMemory(raw, { w: 1920, h: 1079, dpr: 1.5 }, 13)).toBe(0);
    expect(parseQualityMemory('{"rung":6,"dpr":1.5,"w":1920,"h":1080,"extra":1}', SCREEN, 13)).toBe(6);
  });

  it('M6 autoqBudget：有限正数 → budgetMs；0 / 负数 / NaN / Infinity / 空 / 非数字 → 忽略；缺 autoq 一律忽略', () => {
    const b = (s: string): number | 'auto' | undefined => autoQualityFromUrl(s)?.budgetMs;
    expect(b('?autoq=1&autoqBudget=5')).toBe(5);
    expect(b('?autoq=1&autoqBudget=7.25')).toBe(7.25);
    expect(b('?autoq=1&autoqBudget=1e1')).toBe(10);          // Number 接受科学计数
    expect(b('?autoq=1&autoqBudget=%207.5%20')).toBe(7.5);   // 两端空白被 Number 忽略
    expect(b('?autoq=0&autoqBudget=3.3')).toBe(3.3);         // 申请特性但不开：预算照记
    expect(b('?autoqBudget=3.3')).toBeUndefined();           // 没有 autoq：整个选项对象就是 undefined
    for (const v of ['0', '-1', 'abc', 'NaN', 'Infinity', '', '12ms']) {
      expect(b(`?autoq=1&autoqBudget=${v}`), v).toBeUndefined();
    }
    expect(autoQualityFromUrl('?autoq=1&autoqBudget=4&autoqBudget=9')).toEqual({ enabled: true, budgetMs: 4 }); // 同名参数取第一个
    expect(autoQualityFromUrl('?autoq=1&autoqBudget=abc&autoqRemember=1')).toEqual({ enabled: true, remember: true }); // 非法预算不留空键
  });
});

// ── Q 组：队列延迟阈值（UP_BLOCK_QUEUE_FACTOR = 1.5）──────────────────────────
// 稳态流水线里一帧的「提交→完成」延迟本来就可能接近一个显示帧；旧阈值 0.9 把稳态也当成积压
//（165 Hz 真机去负载后只回升一档就被永久挡死）。新阈值放在稳态之上、积压之下：≤ 1.5 帧放行，> 1.5 帧仍挡。
describe('Q 组：队列延迟阈值（显示帧 16.667，阈值 = 1.5 × 显示帧 ≈ 25 ms）', () => {
  it('Q1 稳态队列延迟（1.0 / 1.2 / 1.3 个显示帧）不挡恢复：去负载后与没有队列样本时一样，一路回到第 0 档', () => {
    expect(C.UP_BLOCK_QUEUE_FACTOR).toBe(1.5);
    for (const frames of [1.0, 1.2, 1.3]) {
      const { controller, decisions } = simulate({
        mode: 'gpu', seconds: 12, queueMs: DISPLAY * frames,
        costAt: (r, t) => (t < 6000 ? costOfRung(r) : 4),
      });
      const note = `队列延迟 ${frames} 帧`;
      expect(decisions.map(tag), note).toEqual(['down-hurry 0->2', 'down 2->4', 'up 4->2', 'up 2->0']);
      expect(controller.rung, note).toBe(0);
      expect(controller.metrics.upBlocked, note).toBe(false);
      expect(controller.metrics.queueMs, note).toBeCloseTo(DISPLAY * frames, 9);
    }
  });

  it('Q2 真积压（1.6 个显示帧 > 1.5）仍然挡恢复：远富余也不上调；恰好 1.5 帧不算积压（严格大于）', () => {
    const backlog = simulate({ mode: 'gpu', seconds: 30, startRung: 4, queueMs: DISPLAY * 1.6, costAt: () => 4 });
    expect(backlog.decisions).toHaveLength(0);
    expect(backlog.controller.rung).toBe(4);
    expect(backlog.controller.metrics.queueMs).toBeCloseTo(DISPLAY * 1.6, 9);
    expect(backlog.controller.metrics.upBlocked).toBe(true);
    // 边界：等于阈值不挡 → ratio 0.30 远富余，照常每次跨 2 档回升到 0
    const edge = simulate({ mode: 'gpu', seconds: 8, startRung: 4, queueMs: DISPLAY * 1.5, costAt: () => 4 });
    expect(edge.controller.metrics.upBlocked).toBe(false);
    expect(edge.decisions.map(tag)).toEqual(['up 4->2', 'up 2->0']);
    expect(edge.controller.rung).toBe(0);
  });
});
