import { describe, expect, it } from 'vitest';
import { finiteValues, mean, median, min, max, p95, percentile, spreadPct, summarize } from '../../scripts/bench/lib/stats.mjs';

describe('bench/lib/stats', () => {
  it('finiteValues 过滤 NaN / ±Infinity / 非 number', () => {
    expect(finiteValues([1, NaN, 2, Infinity, -Infinity, '3', null, undefined, 4])).toEqual([1, 2, 4]);
    expect(finiteValues(null)).toEqual([]);
  });

  it('mean / min / max 忽略坏样本；空输入返回 null', () => {
    expect(mean([1, 2, 3, NaN])).toBe(2);
    expect(min([3, 1, 2])).toBe(1);
    expect(max([3, 1, 2])).toBe(3);
    expect(mean([])).toBeNull();
    expect(min([])).toBeNull();
    expect(max([NaN])).toBeNull();
  });

  it('median：奇数取中间、偶数取中间两数平均；坏样本被过滤', () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 3, 2])).toBe(2.5);
    expect(median([1, NaN, 3])).toBe(2);
    expect(median([])).toBeNull();
  });

  it('percentile / p95：nearest-rank（ceil(p/100 × n)），边界夹紧', () => {
    const v = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    expect(percentile(v, 50)).toBe(5);   // ceil(5) = 5 → 第 5 个
    expect(percentile(v, 95)).toBe(10);  // ceil(9.5) = 10 → 第 10 个
    expect(percentile(v, 90)).toBe(9);   // ceil(9) = 9 → 第 9 个
    expect(percentile(v, 0)).toBe(1);
    expect(percentile(v, 100)).toBe(10);
    expect(p95([1, 2, NaN])).toBe(2);
    expect(percentile([], 95)).toBeNull();
    expect(p95([5])).toBe(5);
    expect(percentile(v, NaN)).toBeNull();
  });

  it('summarize：样本数只计有限数，六项统计齐备', () => {
    const s = summarize([4, 1, 3, 2, NaN]);
    expect(s.samples).toBe(4);
    expect(s.minMs).toBe(1);
    expect(s.maxMs).toBe(4);
    expect(s.medianMs).toBe(2.5);
    expect(s.meanMs).toBe(2.5);
    expect(s.p95Ms).toBe(4);
    expect(summarize([])).toEqual({ samples: 0, meanMs: null, medianMs: null, p95Ms: null, minMs: null, maxMs: null });
    expect(summarize([NaN, Infinity]).samples).toBe(0);
  });

  it('spreadPct = (max - min) / median × 100；单样本 / 中位 <= 0 时为 0', () => {
    expect(spreadPct([10, 11, 12])).toBeCloseTo((2 / 11) * 100, 10);
    expect(spreadPct([5])).toBe(0);
    expect(spreadPct([0, 0])).toBe(0);
    expect(spreadPct([])).toBe(0);
  });
});
