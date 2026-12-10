import { describe, it, expect } from 'vitest';
import { splatSortKey, splatInvalidKey } from '../../src/splats/SplatSortKeys';

// 用例与期望值出自任务简报 task-6-brief.md；其中 splatSortKey(1, 24) 的期望值
// 简报写作 0x800fff，经 node 实测 Radix 参考实现（.omc/tmp/radix/src/core/sort.ts
// 的 SortKeys.compute，逐行同式重跑）为 0x80ffff——简报 hex 笔误，此处按参考实现取值。
describe("排序键", () => {
  it("已知距离逐位相等", () => {
    expect(splatSortKey(0, 24)).toBe(0xfeffff);
    // 简报原文 0x800fff，系第 3 个 nibble 位笔误（0 ↔ f），Radix 实测 0x80ffff
    expect(splatSortKey(1, 24)).toBe(0x80ffff);
    expect(splatSortKey(2, 24)).toBe(0x7fffff);
    expect(splatSortKey(1, 32)).toBe(0xc07fffff);
    expect(splatSortKey(1, 16)).toBe(0x7fff);
    expect(splatSortKey(0, 16)).toBe(0xfeff);
  });
  it("距离越大键越小（升序 = 从远到近）；量化步内同键", () => {
    const ks = [0.5, 1, 2, 3, 10, 1234.5, 1e6].map((d) => splatSortKey(d, 24));
    for (let i = 1; i < ks.length; i++) expect(ks[i]).toBeLessThan(ks[i - 1]);
    // R13：自反断言（toBe(自身)）无信息量，换成量化行为——步内同键、跨一步键变小
    // （24 位键对距离按 f 位模式右移 7 位量化；探针实测 1.0000001 → 同键 0x80ffff、1.0001 → 0x80fff9）
    expect(splatSortKey(1.0000001, 24)).toBe(splatSortKey(1, 24));
    expect(splatSortKey(1.0001, 24)).toBeLessThan(splatSortKey(1, 24));
  });
  it("NaN / Infinity / 负数 → 无效键（全 1）", () => {
    expect(splatSortKey(NaN, 24)).toBe(splatInvalidKey(24));
    expect(splatSortKey(Infinity, 16)).toBe(splatInvalidKey(16));
    expect(splatSortKey(-5, 24)).toBe(splatInvalidKey(24));
    for (const b of [16, 24, 32] as const) expect(splatInvalidKey(b)).toBe(2 ** b - 1);
  });
});
